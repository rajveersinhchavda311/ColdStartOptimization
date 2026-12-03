"""Audit for Revision 1 / Phase 1 (calibration backtest).

Checks that the backtest reproduces the published pipeline before any of its
numbers are used:
  A. cached base predictions passed their gate (gate.json) for all 10 series;
  B. reconstructed test sigma_t equals the stored Phase 2 diagnostics sigma_t;
  C. stored EVT VaR / CVaR at alpha=0.99 are reproduced from (xi, beta, u, F_u);
  D. buffer exceedance rate P(z > K_ES) under each deployed condition equals the
     simulator's stored cold-start rate (Azure C1-C4 from Phase 4, Huawei C4 from
     Phase 2), up to the ceil() in p[t] = ceil(d_hat[t]) (tolerance 0.002);
  E. table integrity: 900 rows, no NaN in core columns, rates in [0,1], CIs ordered.

Run from repo root:  py -3.11 scripts/revision1/audit_phase1.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from phase1_calibration import deployed_test_sigma, evt_multipliers  # noqa: E402

OUT = ROOT / "results/revision1/phase1_calibration"
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
P2 = {"azure": ROOT / "results/phase2/azure", "huawei_combined": ROOT / "results/phase2/huawei/combined"}

# A
for ds in P2:
    g = json.loads((OUT / "base_preds" / ds / "gate.json").read_text())
    for m in MODELS:
        check(f"A gate {ds}/{m}", g.get(m, {}).get("pass"), f"rel diff {g.get(m, {}).get('test_pred_rel_diff')}")

# B, C
for ds, p2 in P2.items():
    evt = json.loads((p2 / "evt_parameters.json").read_text())
    for m in MODELS:
        d = np.load(OUT / "base_preds" / ds / f"{m}.npz")
        sig = deployed_test_sigma(d["test_pred"], d["test_lag1"], float(d["sigma_train"]))
        diag = pd.read_csv(p2 / f"RiskAware({m})_diagnostics.csv")["sigma_t"].to_numpy()
        md = float(np.max(np.abs(sig - diag) / diag))
        check(f"B sigma_t {ds}/{m}", md < 1e-9, f"max rel diff {md:.2e}")
        p = evt[f"RiskAware({m})"]
        v, c = evt_multipliers(p, 0.99)
        check(f"C VaR/CVaR {ds}/{m}", abs(v - p["var"]) < 1e-9 and abs(c - p["cvar_z"]) < 1e-9,
              f"VaR {v:.6f} vs {p['var']:.6f}; CVaR {c:.6f} vs {p['cvar_z']:.6f}")

# D
long = pd.read_csv(OUT / "calibration_long.csv")
a99 = long[np.isclose(long.alpha, 0.99)]
p4 = pd.read_csv(ROOT / "results/phase4/azure/summary.csv")
cond = {"C1_static_gaussian": ("static", "Gaussian"), "C2_dynamic_gaussian": ("dynamic_deployed", "Gaussian"),
        "C3_static_evt": ("static", "EVT"), "C4_dynamic_evt": ("dynamic_deployed", "EVT")}
for _, r in p4[p4.condition_id.isin(cond)].iterrows():
    var, meth = cond[r.condition_id]
    row = a99[(a99.dataset == "azure") & (a99.model == r.model) & (a99.variant == var) & (a99.method == meth)].iloc[0]
    diff = row.buf_exc_rate - r.cold_start_rate
    check(f"D {r.condition_id} azure/{r.model}", 0 <= diff < 0.002,
          f"backtest {row.buf_exc_rate:.5f} vs simulator {r.cold_start_rate:.5f}")
hc = pd.read_csv(P2["huawei_combined"] / "comparison.csv")
for m in MODELS:
    sim = float(hc.loc[hc.model == f"RiskAware({m})", "cold_start_rate"].iloc[0])
    row = a99[(a99.dataset == "huawei_combined") & (a99.model == m) & (a99.variant == "dynamic_deployed") & (a99.method == "EVT")].iloc[0]
    diff = row.buf_exc_rate - sim
    check(f"D C4 huawei/{m}", 0 <= diff < 0.002, f"backtest {row.buf_exc_rate:.5f} vs simulator {sim:.5f}")

# E
core = ["K_VaR", "K_ES", "rate", "rate_lo", "rate_hi", "p_kupiec", "buf_exc_rate"]
check("E row count", len(long) == 900, str(len(long)))
check("E no NaN in core columns", not long[core].isna().any().any())
check("E rates in [0,1]", long[["rate", "buf_exc_rate"]].stack().between(0, 1).all())
check("E CI ordered", ((long.rate_lo <= long.rate + 1e-12) & (long.rate <= long.rate_hi + 1e-12)).all())
check("E K_ES > K_VaR", (long.K_ES > long.K_VaR).all())

n_ok = sum(ok for _, ok, _ in checks)
for name, ok, detail in checks:
    if not ok or name.startswith("D"):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
print(f"\nAudit: {n_ok}/{len(checks)} checks passed")
(OUT / "audit_results.json").write_text(json.dumps(
    {"passed": n_ok, "total": len(checks), "checks": [dict(name=n, ok=o, detail=d) for n, o, d in checks]}, indent=2))
sys.exit(0 if n_ok == len(checks) else 1)
