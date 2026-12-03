"""Audit for Revision 1 / Phase 6 (wall-clock benchmark).

  A  gates.json all pass (retrained TCN == cached preds, 22,210 parameters, streaming controller == simulator);
  B  completeness: 10 benchmark items per dataset, 11 training rows per dataset (this run + 10 Phase 3 seeds);
  C  consistency: all timings positive, median <= p95 <= p99; the GPD fit on train includes the rolling-sigma pass
     (fit >= sigma); one online decision (forward p99 + controller p99) is below 1% of the 60 s provisioning step;
     Phase 3 rows copied verbatim from the Phase 3 fit logs.
Run from repo root:  py -3.11 scripts/revision1/audit_phase6.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision1/phase6_benchmark"
B, T = pd.read_csv(R / "benchmark.csv"), pd.read_csv(R / "training.csv")
checks = []


def check(n, ok, d=""):
    checks.append(dict(name=n, ok=bool(ok), detail=d))


g = json.loads((R / "gates.json").read_text())
check("A gates all pass", g["passed"] == g["total"] == 6, f"{g['passed']}/{g['total']}")
check("A env.json present", (R / "env.json").exists())
for ds in ["azure", "huawei_combined"]:
    b, t = B[B.dataset == ds], T[T.dataset == ds]
    check(f"B benchmark items {ds}", len(b) == 10, str(len(b)))
    check(f"B training rows {ds}", len(t) == 11, str(len(t)))
    check(f"C positive & ordered {ds}", ((b.median_us > 0) & (b.median_us <= b.p95_us) & (b.p95_us <= b.p99_us)).all())
    it = b.set_index(["item", b.threads.fillna(0)])
    fit = b[b.item == "gpd_fit_train"].median_us.iloc[0]
    sig = b[b.item == "rolling_sigma_train_vectorized"].median_us.iloc[0]
    check(f"C fit >= sigma pass {ds}", fit >= sig, f"{fit:.0f} vs {sig:.0f} us")
    fwd = b[(b.item == "tcn_predict_one_row_frame")].p99_us.max()
    ctl = b[b.item == "controller_step_sigma_buffer_ceil"].p99_us.iloc[0]
    check(f"C online decision < 1% of 60 s {ds}", (fwd + ctl) < 0.01 * 60e6, f"{(fwd + ctl) / 1e3:.2f} ms")
    lg = json.loads((ROOT / f"results/revision1/phase3_seeds/base_preds/{ds}/fit_log.json").read_text())
    p3 = t[t.source == "phase3 seed run"]
    check(f"C phase3 rows verbatim {ds}", all(lg[str(r.seed)]["seconds"] == r.seconds for r in p3.itertuples()))
n_ok = sum(c["ok"] for c in checks)
for c in checks:
    if not c["ok"]:
        print("FAIL", c["name"], c["detail"])
print(f"Phase 6 audit: {n_ok}/{len(checks)} PASS")
sys.exit(0 if n_ok == len(checks) else 1)
