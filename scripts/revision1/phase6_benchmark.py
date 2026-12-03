"""Revision 1 / Phase 6: wall-clock benchmark of the online wrapper (supports the §V-B complexity claim, R2.6).

Per dataset (Azure, Huawei combined), TCN base model, fixed method (C4, alpha = 0.99, W = 30):
  1  retrain TCN (seed 42, frozen code path) and time it; gate: test predictions == cached base preds (rel <= 1e-6);
     parameter count (paper states 22,210);
  2  single-step forward latency (batch 1, raw tensors and via model.predict on a one-row frame),
     with torch threads = 1 and = default; batch inference over the whole test split per step;
  3  online controller step (residual -> rolling sigma_t over W -> buffer -> ceil), written as a streaming loop;
     gate: its provisioning equals the simulator's vectorized provisioning exactly on every test minute;
  4  offline GPD fit (fit on rolling-sigma-standardized train residuals) and a 7-day-window refit (Phase 5 roll7).
Timings: time.perf_counter_ns, warm-up then repeated; median / p95 / p99 reported. Machine details in env.json.
Training times of the 10 Phase 3 seeds are copied in for spread (same code path).
Outputs: results/revision1/phase6_benchmark/{benchmark.csv, training.csv, env.json, gates.json}
Run from repo root:  py -3.11 scripts/revision1/phase6_benchmark.py
"""
import collections
import contextlib
import io
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
import models.tcn as tcn_mod  # noqa: E402
from rev1_core import DATASETS, BASE, W, load_series, fit_consistent, quiet_evt, evt_K  # noqa: E402
from models.risk_aware_consistent import causal_rolling_sigma  # noqa: E402

OUT = ROOT / "results/revision1/phase6_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
REPS, WARM = 3000, 300
DEFAULT_THREADS = torch.get_num_threads()
rows, gates, train_rows = [], [], []


def stats(ns, label, ds, **kw):
    a = np.asarray(ns, dtype=np.float64) / 1e3  # microseconds
    rows.append(dict(dataset=ds, item=label, n=len(a), median_us=float(np.median(a)), mean_us=float(a.mean()),
                     p95_us=float(np.percentile(a, 95)), p99_us=float(np.percentile(a, 99)), **kw))


def timeit(fn, reps=REPS, warm=WARM):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter_ns()
        fn()
        out.append(time.perf_counter_ns() - t)
    return out


for ds, (ddir, _) in DATASETS.items():
    splits = {k: pd.read_csv(ddir / f"{k}.csv", parse_dates=["timestamp"]) for k in ("train", "val", "test")}
    # ---- 1  training + gate
    torch.set_num_threads(DEFAULT_THREADS)
    tcn_mod.SEED = 42
    model = tcn_mod.TCNModel()
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        model.fit(splits["train"], val_df=splits["val"])
    t_train = time.perf_counter() - t0
    epochs = sum(1 for ln in buf.getvalue().splitlines() if "Epoch" in ln)
    test_x = splits["test"].drop(columns=["concurrency"])
    with contextlib.redirect_stdout(io.StringIO()):
        pred = np.asarray(model.predict(test_x), dtype=np.float64)
    ref = np.load(BASE / ds / "TCN.npz")
    rel = float(np.max(np.abs(pred - ref["test_pred"])) / np.max(np.abs(ref["test_pred"])))
    gates.append(dict(name=f"retrained TCN == cached {ds}", ok=rel <= 1e-6, detail=f"rel {rel:.2e}"))
    n_par = int(sum(p.numel() for p in model.model.parameters()))
    gates.append(dict(name=f"param count == 22210 {ds}", ok=n_par == 22210, detail=str(n_par)))
    train_rows.append(dict(dataset=ds, source="phase6 (this run, seed 42)", seed=42, seconds=round(t_train, 1),
                           epoch_log_lines=epochs, n_train=len(splits["train"])))
    lg = json.loads((ROOT / f"results/revision1/phase3_seeds/base_preds/{ds}/fit_log.json").read_text())
    for k, v in lg.items():
        if k.isdigit():
            train_rows.append(dict(dataset=ds, source="phase3 seed run", seed=int(k), seconds=v["seconds"],
                                   epoch_log_lines=v["epoch_log_lines"], n_train=len(splits["train"])))

    # ---- 2  forward latency
    lag_cols, seas_col = tcn_mod.LAG_COLS[::-1], tcn_mod.SEASONAL_COL
    row = test_x.iloc[[len(test_x) // 2]]
    xs = torch.FloatTensor((row[lag_cols].values - model.feat_mean) / model.feat_std).unsqueeze(1)
    xz = torch.FloatTensor((row[seas_col].values - model.feat_mean) / model.feat_std).unsqueeze(1)
    net = model.model.eval()
    for th in (1, DEFAULT_THREADS):
        torch.set_num_threads(th)
        with torch.no_grad():
            stats(timeit(lambda: net(xs, xz)), "tcn_forward_batch1_tensor", ds, threads=th)
        stats(timeit(lambda: model.predict(row), reps=1000, warm=100), "tcn_predict_one_row_frame", ds, threads=th)
        t = timeit(lambda: model.predict(test_x), reps=10, warm=2)
        stats([x / len(test_x) for x in t], "tcn_batch_predict_per_step", ds, threads=th, n_steps=len(test_x))
    torch.set_num_threads(DEFAULT_THREADS)

    # ---- 3  online controller (streaming) + gate vs simulator provisioning
    s = load_series(ds, "TCN")
    params, z_tr = fit_consistent(s["eps_tr"])
    K = evt_K(params, 0.99)[1]
    lag1 = ref["test_lag1"]
    p_te = ref["test_pred"]
    hist = collections.deque(maxlen=W)
    prov_online = np.empty(len(p_te))
    step_ns = []
    prev = None
    for t in range(len(p_te)):
        t1 = time.perf_counter_ns()
        if prev is not None:
            hist.append(lag1[t] - prev)                      # residual of the previous minute, observable now
        sig = (float(np.std(hist)) + 1e-8) if len(hist) >= W else s["sigma_train"]
        prov_online[t] = max(math.ceil(p_te[t] + sig * K), 0)
        step_ns.append(time.perf_counter_ns() - t1)
        prev = p_te[t]
    stats(step_ns, "controller_step_sigma_buffer_ceil", ds, n_steps=len(p_te))
    prov_sim = np.maximum(np.ceil(p_te + s["sig_dyn"] * K), 0)
    gates.append(dict(name=f"online controller == simulator provisioning {ds}",
                      ok=bool(np.array_equal(prov_online, prov_sim)),
                      detail=f"mismatches {int((prov_online != prov_sim).sum())}/{len(p_te)}"))

    # ---- 4  offline GPD fit and a 7-day refit
    stats(timeit(lambda: fit_consistent(s["eps_tr"]), reps=20, warm=2), "gpd_fit_train", ds, n_obs=len(z_tr))
    z7 = z_tr[-7 * 1440:]
    stats(timeit(lambda: quiet_evt(z7), reps=20, warm=2), "gpd_refit_7day_window", ds, n_obs=len(z7))
    stats(timeit(lambda: causal_rolling_sigma(s["eps_tr"], W), reps=20, warm=2), "rolling_sigma_train_vectorized", ds,
          n_obs=len(s["eps_tr"]))
    print(f"{ds}: done (train {t_train:.0f}s, {epochs} epoch lines)", flush=True)

tcn_mod.SEED = 42
pd.DataFrame(rows).to_csv(OUT / "benchmark.csv", index=False)
pd.DataFrame(train_rows).to_csv(OUT / "training.csv", index=False)
cpu = ""
with contextlib.suppress(Exception):
    import subprocess
    cpu = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                         capture_output=True, text=True, timeout=30).stdout.strip()
env = dict(cpu=cpu or platform.processor(), logical_cpus=os.cpu_count(), torch_default_threads=DEFAULT_THREADS,
           python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
           os=platform.platform(), note="laptop, CPU only, background load not controlled; timings are indicative")
(OUT / "env.json").write_text(json.dumps(env, indent=2))
n_ok = sum(g["ok"] for g in gates)
(OUT / "gates.json").write_text(json.dumps(dict(passed=n_ok, total=len(gates), gates=gates), indent=2))
print(pd.DataFrame(rows).round(2).to_string(index=False))
print(f"Gates: {n_ok}/{len(gates)}")
sys.exit(0 if n_ok == len(gates) else 1)
