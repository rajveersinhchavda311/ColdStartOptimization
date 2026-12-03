"""Revision 1 / Phase 1: cost impact of the candidate CVaR multipliers (Gate A input).

Re-simulates d_hat_t = base_pred_t + sigma_t * K with the deployed rolling sigma_t
and the Phase 2 simulator arithmetic (provisioned = max(ceil(d_hat), 0);
cost = 10*cold + 1*idle), for K from each calibration variant at alpha=0.99.

Gate: the K = stored CVaR_z row must reproduce results/phase2/<ds>/comparison.csv
(total_cost, request_sla, extreme_sla, cold_start_rate) exactly; otherwise exit 1.
Extreme timesteps are read from the stored diagnostics (is_extreme), not recomputed.

Output: results/revision1/phase1_calibration/cost_impact.csv
Run from repo root:  py -3.11 scripts/revision1/phase1_cost_impact.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from phase1_calibration import deployed_test_sigma  # noqa: E402

RES = ROOT / "results/revision1/phase1_calibration"
P2 = {"azure": ROOT / "results/phase2/azure", "huawei_combined": ROOT / "results/phase2/huawei/combined"}
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
L = pd.read_csv(RES / "calibration_long.csv")
L = L[np.isclose(L.alpha, 0.99)]


def sim(pred, actual, extreme):
    prov = np.maximum(np.ceil(pred), 0)
    cold = np.maximum(actual - prov, 0)
    idle = np.maximum(prov - actual, 0)
    return dict(total_cost=float((10 * cold + idle).sum()), cold=float(cold.sum()), idle=float(idle.sum()),
                request_sla=float(1 - cold.sum() / actual.sum()),
                extreme_sla=float(1 - cold[extreme].sum() / actual[extreme].sum()),
                cold_start_rate=float((cold > 0).mean()))


rows, fails = [], []
for ds, p2 in P2.items():
    comp = pd.read_csv(p2 / "comparison.csv").set_index("model")
    evt = json.loads((p2 / "evt_parameters.json").read_text())
    for m in MODELS:
        d = np.load(RES / "base_preds" / ds / f"{m}.npz")
        sig = deployed_test_sigma(d["test_pred"], d["test_lag1"], float(d["sigma_train"]))
        diag = pd.read_csv(p2 / f"RiskAware({m})_diagnostics.csv")
        extreme = diag["is_extreme"].to_numpy(bool)
        actual = d["test_actual"]
        cands = {"none (C0)": 0.0, "deployed EVT": evt[f"RiskAware({m})"]["cvar_z"], "Gaussian": 2.665214}
        for var in ["dynamic_consist", "dynamic_oos"]:
            for meth in ["EVT", "Empirical"]:
                cands[f"{var} {meth}"] = float(L[(L.dataset == ds) & (L.model == m) & (L.variant == var) & (L.method == meth)].K_ES.iloc[0])
        for name, K in cands.items():
            r = sim(d["test_pred"] + sig * K, actual, extreme)
            rows.append(dict(dataset=ds, model=m, candidate=name, K=K, **r))
            if name == "deployed EVT":
                ref = comp.loc[f"RiskAware({m})"]
                for k in ["total_cost", "request_sla", "extreme_sla", "cold_start_rate"]:
                    if not np.isclose(r[k], ref[k], rtol=1e-12, atol=1e-12):
                        fails.append((ds, m, k, r[k], ref[k]))

out = pd.DataFrame(rows)
base = out[out.candidate == "deployed EVT"].set_index(["dataset", "model"]).total_cost
out["cost_vs_deployed"] = out.total_cost / out.set_index(["dataset", "model"]).index.map(base).to_numpy() - 1
out.to_csv(RES / "cost_impact.csv", index=False)
print("GATE:", "PASS (deployed rows reproduce Phase 2 comparison.csv exactly)" if not fails else f"FAIL {fails}")
pd.set_option("display.width", 220)
print(out[["dataset", "model", "candidate", "K", "total_cost", "cost_vs_deployed", "request_sla", "extreme_sla",
           "cold_start_rate"]].round(4).to_string(index=False))
sys.exit(1 if fails else 0)
