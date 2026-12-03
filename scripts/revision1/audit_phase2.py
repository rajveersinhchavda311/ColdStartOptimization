"""Audit for Revision 1 / Phase 2 outputs (results/revision1/phase2_frontier/).

  A  all 36 build gates passed (gates.json);
  B  internal consistency: frontier_alpha dynamic EVT alpha=0.99 == headline RiskAwareC;
     frontier_alpha dynamic EVT_v12 0.99 == headline RiskAware_v12; Gaussian 0.99 (static/dynamic) == ablation C1/C2;
     frontier_K at K=0 == ablation C0;
  C  "same curve" identity: re-simulating frontier_alpha rows at their K reproduces them from frontier_K
     grid neighbours monotonically (cost non-decreasing in K beyond the cost minimum is NOT required; we only
     check cold units non-increasing in K, which must hold since provisioning is monotone in K);
  D  break-even ratios: cost(C0) == cost(C) at r* (within 1e-6 relative);
  E  integrity: row counts, no NaN in core metrics, SLAs in [0, 1].
Run from repo root:  py -3.11 scripts/revision1/audit_phase2.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision1/phase2_frontier"
checks = []


def check(n, ok, d=""):
    checks.append(dict(name=n, ok=bool(ok), detail=d))


g = json.loads((R / "gates.json").read_text())
check("A gates", g["passed"] == g["total"] == 36, f"{g['passed']}/{g['total']}")
H, A = pd.read_csv(R / "headline.csv"), pd.read_csv(R / "ablation.csv")
FA, FK = pd.read_csv(R / "frontier_alpha.csv"), pd.read_csv(R / "frontier_K.csv")
BE = pd.read_csv(R / "breakeven_ratio_vs_C0.csv")
MET = ["total_cost", "request_sla", "extreme_sla", "cold_start_rate"]


def same(a, b):
    return all(np.isclose(a[k], b[k], rtol=1e-12, atol=1e-12) for k in MET)


for (ds, m), h in H.groupby(["dataset", "model"]):
    f = FA[(FA.dataset == ds) & (FA.model == m) & np.isclose(FA.alpha, 0.99)]
    a = A[(A.dataset == ds) & (A.model == m)].set_index("condition")
    hh = h.set_index("config")
    check(f"B RiskAwareC {ds}/{m}", same(f[(f.sigma == "dynamic") & (f.method == "EVT")].iloc[0], hh.loc["RiskAwareC"]))
    check(f"B v12 {ds}/{m}", same(f[(f.sigma == "dynamic") & (f.method == "EVT_v12")].iloc[0], hh.loc["RiskAware_v12"]))
    check(f"B C1 {ds}/{m}", same(f[(f.sigma == "static") & (f.method == "Gaussian")].iloc[0], a.loc["C1_static_gaussian"]))
    check(f"B C2 {ds}/{m}", same(f[(f.sigma == "dynamic") & (f.method == "Gaussian")].iloc[0], a.loc["C2_dynamic_gaussian"]))
    check(f"B C3 {ds}/{m}", same(f[(f.sigma == "static") & (f.method == "EVT")].iloc[0], a.loc["C3_static_evt"]))
    for st in ["static", "dynamic"]:
        k = FK[(FK.dataset == ds) & (FK.model == m) & (FK.sigma == st)].sort_values("K")
        check(f"B K=0 {st} {ds}/{m}", same(k.iloc[0], a.loc["C0_no_buffer"]))
        check(f"C monotone cold {st} {ds}/{m}", (np.diff(k.cold_units.to_numpy()) <= 1e-9).all())
    b = BE[(BE.dataset == ds) & (BE.model == m)].iloc[0]
    for c in a.index.drop("C0_no_buffer"):
        r = b[c]
        c0 = r * a.loc["C0_no_buffer", "cold_units"] + a.loc["C0_no_buffer", "idle_units"]
        cc = r * a.loc[c, "cold_units"] + a.loc[c, "idle_units"]
        check(f"D breakeven {c} {ds}/{m}", abs(c0 - cc) / c0 < 1e-9)

check("E rows", (len(H), len(A), len(FA), len(FK)) == (30, 60, 10 * 7 * 11, 10 * 2 * 401), str((len(H), len(A), len(FA), len(FK))))
check("E no NaN", not FA[MET].isna().any().any() and not FK[MET].isna().any().any())
check("E SLA range", FA[["request_sla", "extreme_sla", "extreme_sla_p95"]].stack().between(0, 1).all())

n = sum(c["ok"] for c in checks)
for c in checks:
    if not c["ok"]:
        print("FAIL", c)
print(f"Audit: {n}/{len(checks)} checks passed")
(R / "audit_results.json").write_text(json.dumps(dict(passed=n, total=len(checks), checks=checks), indent=2))
sys.exit(0 if n == len(checks) else 1)
