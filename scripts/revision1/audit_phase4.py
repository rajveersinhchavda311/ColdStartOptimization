"""Audit for Revision 1 / Phase 4.

  A  gates: regions R1-R5 reproduce stored v12 sigma_train / xi / CVaR_z for all 5 models (gate.json);
     Quantile-TCN shim (MSE passthrough) reproduces the cached TCN on both datasets; 3 tau files each;
  B  comparators: Static P90 == frozen Phase 1; EVT_C4(0.99) == Phase 2 headline RiskAwareC;
     monotonicity in the target level for EVT_C4 / SCP_abs / SCP_norm / CQR (cold units non-increasing);
  C  regions: Azure / combined RiskAware_v12 and RiskAwareC rows == Phase 2 headline; v12 rows for R1-R5
     use the stored CVaR_z (recomputed check);
  D  matched: the dynamic-sigma min cost at RiskAwareC's own SLA is <= its cost (+2% grid tolerance);
     selection-rule regrets recomputed from region_matched.csv;
  E  integrity: no NaN in core metrics, SLAs in [0,1], expected row counts.
Run from repo root:  py -3.11 scripts/revision1/audit_phase4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "results/revision1/phase4_baselines"
RG = ROOT / "results/revision1/phase4_regions"
BP = ROOT / "results/revision1/phase1_calibration/base_preds"
H2 = pd.read_csv(ROOT / "results/revision1/phase2_frontier/headline.csv")
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
checks = []


def check(n, ok, d=""):
    checks.append(dict(name=n, ok=bool(ok), detail=d))


for r in range(1, 6):
    g = json.loads((BP / f"huawei_R{r}" / "gate.json").read_text())
    check(f"A region R{r} gates", all(g[m]["pass"] for m in MODELS + ["Static_P90"]),
          str({m: g[m].get("cvar_diff") for m in MODELS}))
for ds in ["azure", "huawei_combined"]:
    g = json.loads((B / "quantile_tcn" / ds / "shim_gate.json").read_text())
    check(f"A QTCN shim gate {ds}", g["pass_"], f"rel diff {g['rel_diff']:.2e}")
    check(f"A QTCN files {ds}", len(list((B / "quantile_tcn" / ds).glob("QTCN_tau*.npz"))) == 3)

ST, C = pd.read_csv(B / "static_baselines.csv"), pd.read_csv(B / "comparators.csv")
for ds, f in [("azure", "results/phase1/azure/comparison.csv"), ("huawei_combined", "results/phase1/huawei/combined/comparison.csv")]:
    ref = pd.read_csv(ROOT / f).set_index("model").loc["Static_P90"]
    s = ST[(ST.dataset == ds) & (ST.model == "Static_P90")].iloc[0]
    check(f"B Static_P90 {ds}", all(np.isclose(s[k], ref[k], rtol=1e-12) for k in ["total_cost", "request_sla", "extreme_sla"]))
    for m in MODELS:
        e = C[(C.dataset == ds) & (C.model == m) & (C.method == "EVT_C4") & np.isclose(C.level, 0.99)].iloc[0]
        h = H2[(H2.dataset == ds) & (H2.model == m) & (H2.config == "RiskAwareC")].iloc[0]
        check(f"B EVT_C4 {ds}/{m}", np.isclose(e.total_cost, h.total_cost, rtol=1e-12))
        for meth in ["EVT_C4", "SCP_abs", "SCP_norm", "CQR(QTCN0.99)"]:
            g = C[(C.dataset == ds) & (C.model == m) & (C.method == meth)].sort_values("level")
            if len(g):
                check(f"B monotone {meth} {ds}/{m}", (np.diff(g.cold_units.to_numpy()) <= 1e-9).all())

RR = pd.read_csv(RG / "region_results.csv")
for ds in ["azure", "huawei_combined"]:
    for m in MODELS:
        for cfg in ["RiskAware_v12", "RiskAwareC"]:
            a = RR[(RR.dataset == ds) & (RR.model == m) & (RR.config == cfg)].iloc[0]
            h = H2[(H2.dataset == ds) & (H2.model == m) & (H2.config == cfg)].iloc[0]
            check(f"C {cfg} {ds}/{m}", np.isclose(a.total_cost, h.total_cost, rtol=1e-12)
                  and np.isclose(a.extreme_sla, h.extreme_sla, rtol=1e-12))
E = pd.read_csv(RG / "region_evt.csv")
for r in range(1, 6):
    st = json.loads((ROOT / f"results/phase2/huawei/R{r}/evt_parameters.json").read_text())
    e = E[E.dataset == f"huawei_R{r}"].set_index("model")
    check(f"C v12 CVaR R{r}", all(abs(e.loc[m, "cvar_v12"] - st[f"RiskAware({m})"]["cvar_z"]) < 1e-9 for m in MODELS))

M = pd.read_csv(RG / "region_matched.csv")
check("D dynamic min <= fixed cost", (M.dynamic_cost <= M.fixed_cost * 1.02).all(),
      f"max ratio {(M.dynamic_cost / M.fixed_cost).max():.4f}")
SR = pd.read_csv(RG / "selection_rule.csv")
for tm, x in M.groupby("target_metric"):
    best = np.minimum(x.dynamic_cost, x.static_cost)
    s = SR[SR.target_metric == tm].iloc[0]
    check(f"D regret recompute {tm}", np.isclose((x.dynamic_cost / best - 1).mean(), s.regret_always_dynamic)
          and np.isclose((x.static_cost / best - 1).mean(), s.regret_always_static))

core = ["total_cost", "request_sla", "extreme_sla", "cold_start_rate"]
check("E no NaN", not C[core].isna().any().any() and not RR[core].isna().any().any())
check("E SLA range", C[["request_sla", "extreme_sla"]].stack().between(0, 1).all())
n_lv = 16
exp_c = 2 * 5 * 4 * n_lv + 2 * (3 + n_lv)
check("E comparator rows", len(C) == exp_c, f"{len(C)} vs {exp_c}")
check("E region rows", len(RR) == 7 * 5 * 3 + 5, str(len(RR)))

n = sum(c["ok"] for c in checks)
for c in checks:
    if not c["ok"]:
        print("FAIL", c)
print(f"Audit: {n}/{len(checks)} checks passed")
(B / "audit_results.json").write_text(json.dumps(dict(passed=n, total=len(checks), checks=checks), indent=2))
sys.exit(0 if n == len(checks) else 1)
