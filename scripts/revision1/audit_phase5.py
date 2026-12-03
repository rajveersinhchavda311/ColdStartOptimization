"""Audit for Revision 1 / Phase 5 (distribution shift, W sensitivity, extreme diagnostic).

  A  gates.json all pass (frozen == RiskAwareC, W30 == frozen, for 7 sets x 5 models);
  B  frozen @ 0.99 re-checked against Phase 2 headline / Phase 4 region_results (cost, both SLAs);
     W = 30 rows of w_sensitivity == frozen @ 0.99 (cost) and CVaR_z == frozen path CVaR_z(0.99);
  C  monotonicity: cold units non-increasing in alpha for every variant (K rises with alpha on every day);
  D  matched.csv recomputed from variants.csv (min cost reaching the frozen 0.99 SLA); frozen column <= frozen cost at 0.99
     (equal unless the SLA plateaus at 1.0 below alpha = 0.99, where the cheaper alpha is taken, as for every variant);
  E  causality / schedule: frozen & trainval have one fit; rolling/expanding one fit per test day;
     roll7 / roll14 n_fit <= window size; expanding n_fit strictly increasing; trainval n_fit > frozen n_fit;
  F  integrity: expected row counts, no NaN in core metrics, SLAs in [0,1], diagnostic ranges.
Run from repo root:  py -3.11 scripts/revision1/audit_phase5.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision1/phase5_shift"
H2 = pd.read_csv(ROOT / "results/revision1/phase2_frontier/headline.csv")
RR = pd.read_csv(ROOT / "results/revision1/phase4_regions/region_results.csv")
V = pd.read_csv(R / "variants.csv")
P = pd.read_csv(R / "cvar_path.csv")
WS = pd.read_csv(R / "w_sensitivity.csv")
M = pd.read_csv(R / "matched.csv")
D = pd.read_csv(R / "extreme_diagnostic.csv")
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
SETS = ["azure", "huawei_combined"] + [f"huawei_R{i}" for i in range(1, 6)]
VARS = ["frozen", "trainval", "roll7", "roll14", "expanding"]
DAY = 1440
checks = []


def check(n, ok, d=""):
    checks.append(dict(name=n, ok=bool(ok), detail=d))


g = json.loads((R / "gates.json").read_text())
check("A gates.json all pass", g["passed"] == g["total"] == 70, f"{g['passed']}/{g['total']}")

for ds in SETS:
    for m in MODELS:
        f = V[(V.dataset == ds) & (V.model == m) & (V.variant == "frozen") & np.isclose(V.alpha, 0.99)].iloc[0]
        src = H2 if ds in ("azure", "huawei_combined") else RR
        ref = src[(src.dataset == ds) & (src.model == m) & (src.config == "RiskAwareC")].iloc[0]
        check(f"B frozen==RiskAwareC {ds}/{m}",
              all(np.isclose(f[k], ref[k], rtol=1e-12) for k in ["total_cost", "request_sla", "extreme_sla"]))
        w = WS[(WS.dataset == ds) & (WS.model == m) & (WS.W == 30)].iloc[0]
        pc = P[(P.dataset == ds) & (P.model == m) & (P.variant == "frozen")].iloc[0]
        check(f"B W30 {ds}/{m}", np.isclose(w.total_cost, f.total_cost, rtol=1e-12)
              and np.isclose(w.cvar_z, pc.cvar_099, rtol=1e-9) and np.isclose(w.xi, pc.xi, rtol=1e-9))
        for v in VARS:
            gv = V[(V.dataset == ds) & (V.model == m) & (V.variant == v)].sort_values("alpha")
            check(f"C monotone {v} {ds}/{m}", (np.diff(gv.cold_units.to_numpy()) <= 1e-9).all()
                  and (np.diff(gv.K_mean.to_numpy()) > 0).all())
        # D matched recompute
        gm = V[(V.dataset == ds) & (V.model == m)]
        for col in ["request_sla", "extreme_sla", "extreme_sla_p95"]:
            row = M[(M.dataset == ds) & (M.model == m) & (M.target_metric == col)].iloc[0]
            ok = np.isclose(row.target, f[col], rtol=1e-12) and row.frozen <= f.total_cost * (1 + 1e-12)
            for v in VARS:
                gv = gm[(gm.variant == v) & (gm[col] >= row.target - 1e-12)]
                exp = gv.total_cost.min() if len(gv) else np.nan
                ok &= (np.isnan(exp) and np.isnan(row[v])) or np.isclose(exp, row[v], rtol=1e-12)
            check(f"D matched {col} {ds}/{m}", ok)
        # E schedule / causality
        pp = P[(P.dataset == ds) & (P.model == m)]
        nd = pp[pp.variant == "roll7"].day.nunique()
        fr, tv = pp[pp.variant == "frozen"], pp[pp.variant == "trainval"]
        e = pp[pp.variant == "expanding"].sort_values("day")
        check(f"E schedule {ds}/{m}",
              len(fr) == 1 and len(tv) == 1 and nd >= 3
              and all(pp[pp.variant == v].day.tolist() == list(range(nd)) for v in ["roll7", "roll14", "expanding"])
              and (pp[pp.variant == "roll7"].n_fit <= 7 * DAY).all() and (pp[pp.variant == "roll14"].n_fit <= 14 * DAY).all()
              and (np.diff(e.n_fit.to_numpy()) > 0).all() and tv.n_fit.iloc[0] > fr.n_fit.iloc[0]
              and e.n_fit.iloc[0] == tv.n_fit.iloc[0],
              f"days={nd}")

core = ["total_cost", "cold_units", "idle_units", "request_sla", "extreme_sla", "extreme_sla_p95", "var_exc_rate"]
check("F variants rows", len(V) == 7 * 5 * 5 * 16, str(len(V)))
check("F w_sensitivity rows", len(WS) == 7 * 5 * 4, str(len(WS)))
check("F matched rows", len(M) == 7 * 5 * 3, str(len(M)))
check("F diagnostic rows", len(D) == 7 * 5, str(len(D)))
check("F no NaN core", not V[core].isna().any().any() and not WS[core].isna().any().any())
check("F SLAs in [0,1]", all(((x >= 0) & (x <= 1)).all() for x in
                             [V.request_sla, V.extreme_sla, V.extreme_sla_p95, WS.request_sla, WS.extreme_sla]))
check("F VaR exceedance shrinks with alpha", all(x.sort_values("alpha").var_exc_rate.is_monotonic_decreasing
                                                   for _, x in V.groupby(["dataset", "model", "variant"])))
check("F diagnostic ranges", D.effective_lag.between(0, 5).all()
      and D.share_cold_in_extreme.dropna().between(0, 1).all() and (D.n_extreme > 0).all()
      and (D.sigma_extreme > 0).all())

n_ok = sum(c["ok"] for c in checks)
for c in checks:
    if not c["ok"]:
        print("FAIL", c["name"], c["detail"])
print(f"Phase 5 audit: {n_ok}/{len(checks)} PASS")
sys.exit(0 if n_ok == len(checks) else 1)
