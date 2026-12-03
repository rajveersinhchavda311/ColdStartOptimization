"""Revision 1 / Phase 5: distribution shift (R1.11) and W sensitivity of the fixed method.

All on cached, gate-verified base predictions (no base-model retraining; only the buffer adapts).
Train -> val -> test are contiguous minute series, so one residual timeline is built per series:
eps_all = [train, val, test] residuals, z_all = eps_all / causal rolling sigma (W), as in the fixed fit.
Inference always uses the deployed sigma_t rule (unchanged); variants differ only in CVaR_z(t):

  frozen     fixed C4: GPD fitted once on train z                         (== Phase 2 headline, gate)
  trainval   fitted once on train+val z (widened calibration)
  roll7      refit at test start and at every following day boundary on the last 7 days of z
  roll14     same, last 14 days (Azure has only 10.4 days of history before test: uses what exists)
  expanding  refit daily on all z observed so far (train + val + test-so-far)
A refit at test minute tau only uses z with global index < tau (causal: residual at t-1 is known at t).

Per variant x alpha (16-level grid): simulator metrics, VaR(alpha) exceedance and ES ratio of test z.
W sensitivity: fixed method with W in {15, 30, 60, 120} for fit AND inference (W = 30 is the gate).
Diagnostic (E6): base-forecast behaviour on the P99 extreme steps (bias, MAE, effective lag, sigma_t, buffer).

Sets: Azure, Huawei combined, R1-R5; models: the 5 wrappable models.
Outputs: results/revision1/phase5_shift/{variants.csv, cvar_path.csv, w_sensitivity.csv, matched.csv,
         extreme_diagnostic.csv, gates.json}
Run from repo root:  py -3.11 scripts/revision1/phase5_shift.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import MODELS, BASE, load_series, simulate, evt_K, quiet_evt  # noqa: E402
from models.risk_aware_consistent import causal_rolling_sigma  # noqa: E402

OUT = ROOT / "results/revision1/phase5_shift"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["azure", "huawei_combined"] + [f"huawei_R{i}" for i in range(1, 6)]
LEVELS = [0.90, 0.925, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.9925, 0.995, 0.9965, 0.9975, 0.9985,
          0.999, 0.9995]
DAY, W0 = 1440, 30
H2 = pd.read_csv(ROOT / "results/revision1/phase2_frontier/headline.csv")
RR = pd.read_csv(ROOT / "results/revision1/phase4_regions/region_results.csv")
gates = []


def sigma_deployed(pred, lag1, s_tr, W):
    n = len(pred)
    sig = np.full(n, s_tr)
    hist = []
    for t in range(1, n):
        hist.append(lag1[t] - pred[t - 1])
        if len(hist) >= W:
            sig[t] = float(np.std(hist[-W:])) + 1e-8
    return sig


var_rows, path_rows, w_rows, diag_rows = [], [], [], []
for ds in SETS:
    for m in MODELS:
        s = load_series(ds, m)
        d = np.load(BASE / ds / f"{m}.npz")
        eps_tr, eps_va, eps_te = s["eps_tr"], d["val_actual"] - d["val_pred"], s["actual"] - s["pred"]
        n_tr, n_va, n_te = len(eps_tr), len(eps_va), len(eps_te)
        eps_all = np.concatenate([eps_tr, eps_va, eps_te])
        z_all = eps_all / causal_rolling_sigma(eps_all, W0)        # NaN for the first W0 entries
        t0 = n_tr + n_va                                            # global index of the first test minute
        sig = s["sig_dyn"]
        z_te = eps_te / sig

        def fit(lo, hi):
            z = z_all[max(lo, W0):hi]
            return quiet_evt(z[~np.isnan(z)])

        # per-day parameter schedule for each variant: list of (start_in_test, params)
        days = list(range(0, n_te, DAY))
        sched = {"frozen": [(0, fit(0, n_tr))], "trainval": [(0, fit(0, t0))],
                 "roll7": [(k, fit(t0 + k - 7 * DAY, t0 + k)) for k in days],
                 "roll14": [(k, fit(t0 + k - 14 * DAY, t0 + k)) for k in days],
                 "expanding": [(k, fit(0, t0 + k)) for k in days]}
        for v, sc in sched.items():
            for k, p in sc:
                path_rows.append(dict(dataset=ds, model=m, variant=v, day=k // DAY, xi=p["xi"], cvar_099=p["cvar_z"],
                                      n_fit=p.get("n_total")))
            starts = [k for k, _ in sc] + [n_te]
            for a in LEVELS:
                Kv, Ke = np.empty(n_te), np.empty(n_te)
                for (k, p), k2 in zip(sc, starts[1:]):
                    Kv[k:k2], Ke[k:k2] = evt_K(p, a)
                r = simulate(s["pred"] + sig * Ke, s["actual"], s["ext99"], s["ext95"])
                exc = z_te > Kv
                var_rows.append(dict(dataset=ds, model=m, variant=v, alpha=a, K_mean=float(Ke.mean()),
                                     var_exc_rate=float(exc.mean()),
                                     es_ratio=float(z_te[exc].mean() / Ke[exc].mean()) if exc.any() else np.nan, **r))
        # gate: frozen @ 0.99 == Phase 2 headline / Phase 4 region RiskAwareC
        f = [r for r in var_rows if r["dataset"] == ds and r["model"] == m and r["variant"] == "frozen"
             and r["alpha"] == 0.99][0]
        ref = (H2[(H2.dataset == ds) & (H2.model == m) & (H2.config == "RiskAwareC")]
               if ds in ("azure", "huawei_combined") else RR[(RR.dataset == ds) & (RR.model == m) & (RR.config == "RiskAwareC")])
        ref = ref.iloc[0]
        gates.append(dict(name=f"frozen==RiskAwareC {ds}/{m}", ok=bool(np.isclose(f["total_cost"], ref.total_cost, rtol=1e-12)
                                                                       and np.isclose(f["extreme_sla"], ref.extreme_sla, rtol=1e-12))))

        # ---- W sensitivity (fit and apply with the same W)
        lag1 = d["test_lag1"]
        for Wk in [15, 30, 60, 120]:
            sg = causal_rolling_sigma(eps_tr, Wk)
            p = quiet_evt(eps_tr[Wk:] / sg[Wk:])
            sgt = sigma_deployed(s["pred"], lag1, s["sigma_train"], Wk)
            vk, ck = evt_K(p, 0.99)
            r = simulate(s["pred"] + sgt * ck, s["actual"], s["ext99"], s["ext95"])
            w_rows.append(dict(dataset=ds, model=m, W=Wk, xi=p["xi"], cvar_z=ck,
                               var_exc_rate=float(((eps_te / sgt) > vk).mean()), **r))
            if Wk == 30:
                gates.append(dict(name=f"W30==frozen {ds}/{m}", ok=bool(np.isclose(r["total_cost"], f["total_cost"], rtol=1e-12))))

        # ---- extreme-step diagnostic (base forecast + fixed buffer)
        e = s["ext99"]
        act, pr = s["actual"], s["pred"]
        lag_mae = {k: float(np.abs(pr[e][k:] - np.roll(act, k)[e][k:]).mean()) for k in range(0, 6)}
        buf = sig * sched["frozen"][0][1]["cvar_z"]
        cold = np.maximum(act - np.maximum(np.ceil(pr + buf), 0), 0)
        diag_rows.append(dict(dataset=ds, model=m, n_extreme=int(e.sum()),
                              mean_underpred=float((act[e] - pr[e]).mean()), mae_extreme=float(np.abs(act[e] - pr[e]).mean()),
                              mae_all=float(np.abs(act - pr).mean()), effective_lag=int(min(lag_mae, key=lag_mae.get)),
                              sigma_extreme=float(sig[e].mean()), sigma_all=float(sig.mean()), buffer_extreme=float(buf[e].mean()),
                              share_cold_in_extreme=float(cold[e].sum() / cold.sum()) if cold.sum() else np.nan))
    print(f"{ds}: done", flush=True)

V = pd.DataFrame(var_rows)
V.to_csv(OUT / "variants.csv", index=False)
pd.DataFrame(path_rows).to_csv(OUT / "cvar_path.csv", index=False)
pd.DataFrame(w_rows).to_csv(OUT / "w_sensitivity.csv", index=False)
pd.DataFrame(diag_rows).to_csv(OUT / "extreme_diagnostic.csv", index=False)

# matched: min cost along each variant's alpha curve to reach the frozen variant's SLA at alpha = 0.99
mt = []
for (ds, m), g in V.groupby(["dataset", "model"]):
    fr = g[(g.variant == "frozen") & np.isclose(g.alpha, 0.99)].iloc[0]
    for col in ["request_sla", "extreme_sla", "extreme_sla_p95"]:
        r = dict(dataset=ds, model=m, target_metric=col, target=fr[col])
        for v, gv in g.groupby("variant"):
            ok = gv[gv[col] >= fr[col] - 1e-12]
            r[v] = float(ok.total_cost.min()) if len(ok) else np.nan
        mt.append(r)
pd.DataFrame(mt).to_csv(OUT / "matched.csv", index=False)
n_ok = sum(g["ok"] for g in gates)
(OUT / "gates.json").write_text(json.dumps(dict(passed=n_ok, total=len(gates), gates=gates), indent=2))
print(f"Gates: {n_ok}/{len(gates)}")
sys.exit(0 if n_ok == len(gates) else 1)
