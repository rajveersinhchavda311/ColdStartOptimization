"""Audit for Revision 1 / Phase 3 (results/revision1/phase3_stats/, phase3_seeds/).

  A  seed-42 retraining reproduced the cached predictions (fit_log gate) on both datasets; 10 seed files each;
  B  bootstrap point estimates == Phase 2 ablation; paired diff == difference of point estimates; lo <= hi;
  C  seed runs: seed 42 rows == Phase 2 ablation; summary mean/sd recomputed from seed_runs; t-CI contains mean;
  D  integrity: row counts, no NaN in core columns, SLAs in [0,1].
Run from repo root:  py -3.11 scripts/revision1/audit_phase3.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ST = ROOT / "results/revision1/phase3_stats"
SD = ROOT / "results/revision1/phase3_seeds/base_preds"
ABL = pd.read_csv(ROOT / "results/revision1/phase2_frontier/ablation.csv")
checks = []


def check(n, ok, d=""):
    checks.append(dict(name=n, ok=bool(ok), detail=d))


for ds in ["azure", "huawei_combined"]:
    log = json.loads((SD / ds / "fit_log.json").read_text())
    check(f"A seed42 gate {ds}", log.get("gate_seed42_rel_diff", 1) <= 1e-6, str(log.get("gate_seed42_rel_diff")))
    check(f"A 10 seed files {ds}", len(list((SD / ds).glob("TCN_seed*.npz"))) == 10)

CI, P = pd.read_csv(ST / "bootstrap_ci.csv"), pd.read_csv(ST / "paired_differences.csv")
for (ds, m, cid), g in CI[CI.block == 60].groupby(["dataset", "model", "condition"]):
    ref = ABL[(ABL.dataset == ds) & (ABL.model == m) & (ABL.condition == cid)].iloc[0]
    check(f"B point {ds}/{m}/{cid}", all(np.isclose(r.point, ref[r.metric], rtol=1e-12) for r in g.itertuples()))
pt = CI.set_index(["dataset", "model", "condition", "block", "metric"]).point
ok = all(np.isclose(r.diff, pt[(r.dataset, r.model, "C4_dynamic_evt_consistent", r.block, r.metric)]
                    - pt[(r.dataset, r.model, r.comparison.split(" - ")[1], r.block, r.metric)], rtol=1e-9, atol=1e-12)
         for r in P.itertuples())
check("B paired diff == point difference", ok)
check("B lo <= hi", (CI.lo <= CI.hi).all() and (P.lo <= P.hi).all())

R, S = pd.read_csv(ST / "seed_runs.csv"), pd.read_csv(ST / "seed_summary.csv")
for (ds, cid), g in R[R.seed == 42].groupby(["dataset", "condition"]):
    ref = ABL[(ABL.dataset == ds) & (ABL.model == "TCN") & (ABL.condition == cid)].iloc[0]
    check(f"C seed42 {ds}/{cid}", all(np.isclose(g.iloc[0][k], ref[k], rtol=1e-12)
                                      for k in ["total_cost", "request_sla", "extreme_sla", "cold_start_rate"]))
ok = True
for r in S.itertuples():
    x = R[(R.dataset == r.dataset) & (R.condition == r.condition)][r.metric]
    ok &= np.isclose(x.mean(), r.mean, rtol=1e-12) and np.isclose(x.std(ddof=1), r.sd, rtol=1e-9, atol=1e-15)
    ok &= r.ci_lo <= r.mean <= r.ci_hi
check("C summary recomputed", ok)

check("D rows", (len(CI), len(P), len(R)) == (2 * 2 * 5 * 6 * 6, 2 * 2 * 5 * 4 * 6, 2 * 10 * 6),
      str((len(CI), len(P), len(R))))
check("D no NaN", not R[["total_cost", "request_sla", "extreme_sla", "cvar_fixed"]].isna().any().any()
      and not CI[["point", "lo", "hi"]].isna().any().any())
check("D SLA range", R[["request_sla", "extreme_sla", "extreme_sla_p95"]].stack().between(0, 1).all())

n = sum(c["ok"] for c in checks)
for c in checks:
    if not c["ok"]:
        print("FAIL", c)
print(f"Audit: {n}/{len(checks)} checks passed")
(ST / "audit_results.json").write_text(json.dumps(dict(passed=n, total=len(checks), checks=checks), indent=2))
sys.exit(0 if n == len(checks) else 1)
