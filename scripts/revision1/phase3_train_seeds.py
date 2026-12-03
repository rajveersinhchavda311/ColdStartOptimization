"""Revision 1 / Phase 3 (step A): train TCN under 10 seeds on Azure and Huawei combined.

The frozen TCN code reads the module global models.tcn.SEED inside fit() (set_seed and the
DataLoader generator); we set it per run without editing the model file. Everything else is the
Phase 2 code path (val_df early stopping, deterministic CPU).

Gate: seed 42 must reproduce the gate-verified cached predictions
(results/revision1/phase1_calibration/base_preds/<ds>/TCN.npz) to <= 1e-6 relative on all splits.
Resumable: an existing seed file is skipped.

Outputs: results/revision1/phase3_seeds/base_preds/<ds>/TCN_seed<k>.npz (+ fit_log.json)
Run from repo root:  py -3.11 scripts/revision1/phase3_train_seeds.py
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import models.tcn as tcn_mod  # noqa: E402

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
DATASETS = {"azure": ROOT / "data/processed/azure", "huawei_combined": ROOT / "data/processed/huawei/combined"}
CACHE = ROOT / "results/revision1/phase1_calibration/base_preds"
OUT = ROOT / "results/revision1/phase3_seeds/base_preds"

fails = []
for ds, ddir in DATASETS.items():
    od = OUT / ds
    od.mkdir(parents=True, exist_ok=True)
    logp = od / "fit_log.json"
    log = json.loads(logp.read_text()) if logp.exists() else {}
    splits = {k: pd.read_csv(ddir / f"{k}.csv", parse_dates=["timestamp"]) for k in ("train", "val", "test")}
    for seed in SEEDS:
        f = od / f"TCN_seed{seed}.npz"
        if f.exists():
            print(f"{ds} seed {seed}: exists, skip", flush=True)
            continue
        t0 = time.time()
        tcn_mod.SEED = seed
        model = tcn_mod.TCNModel()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            model.fit(splits["train"], val_df=splits["val"])
            preds = {k: np.asarray(model.predict(df.drop(columns=["concurrency"])), dtype=np.float64)
                     for k, df in splits.items()}
        epochs = sum(1 for line in buf.getvalue().splitlines() if "Epoch" in line)
        if seed == 42:
            ref = np.load(CACHE / ds / "TCN.npz")
            rel = max(float(np.max(np.abs(preds[k] - ref[f"{k}_pred"])) / np.max(np.abs(ref[f"{k}_pred"])))
                      for k in ("train", "val", "test"))
            ok = rel <= 1e-6
            print(f"{ds} seed 42 GATE: rel diff {rel:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
            log["gate_seed42_rel_diff"] = rel
            if not ok:
                fails.append(ds)
                logp.write_text(json.dumps(log, indent=2))
                break
        np.savez(f, train_pred=preds["train"], val_pred=preds["val"], test_pred=preds["test"])
        log[str(seed)] = dict(seconds=round(time.time() - t0, 1), epoch_log_lines=epochs)
        logp.write_text(json.dumps(log, indent=2))
        print(f"{ds} seed {seed}: done in {time.time() - t0:.0f}s", flush=True)
tcn_mod.SEED = 42
print("SUMMARY:", "ALL OK" if not fails else f"GATE FAILED {fails}")
sys.exit(1 if fails else 0)
