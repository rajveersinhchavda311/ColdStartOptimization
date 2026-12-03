"""Revision 1 / Phase 3 (step B): moving-block bootstrap CIs and paired tests over the test timeline.

For each dataset x model (seed-42 base predictions, gate-verified) and each condition
C0, C1, C2, C3, C4_v12, C4 (fixed, consistent standardization), resample the test timeline with a
circular moving-block bootstrap (block 60 and 1440 minutes, B = 1000). The same resampled indices are
used for every condition of a dataset, so differences are paired.

Per condition: 95% percentile CIs for request SLA, extreme SLA (P99 and P95 sets), total cost (10:1),
cold units, cold-start rate.
Paired: C4 - X for X in {C0, C2, C3, C4_v12}: CI of the difference and the share of resamples with the
difference > 0; Wilcoxon signed-rank on per-step cost differences (reported, but per-step costs are
autocorrelated so its p-value is anti-conservative; the block-bootstrap CI is the primary result).

Point estimates must equal results/revision1/phase2_frontier/ablation.csv (gate).
Outputs: results/revision1/phase3_stats/bootstrap_ci.csv, paired_differences.csv
Run from repo root:  py -3.11 scripts/revision1/phase3_bootstrap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import DATASETS, MODELS, K_GAUSS_99, load_series, fit_consistent  # noqa: E402

OUT = ROOT / "results/revision1/phase3_stats"
OUT.mkdir(parents=True, exist_ok=True)
B, BLOCKS, SEED = 1000, [60, 1440], 20261203
PAIRS = ["C0_no_buffer", "C2_dynamic_gaussian", "C3_static_evt", "C4_v12_dynamic_evt"]
C4 = "C4_dynamic_evt_consistent"
ABL = pd.read_csv(ROOT / "results/revision1/phase2_frontier/ablation.csv")


def circ_blocks(n, block, rng):
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, k))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(B, -1)[:, :n]


def per_step(pred, actual):
    prov = np.maximum(np.ceil(pred), 0)
    return np.maximum(actual - prov, 0), np.maximum(prov - actual, 0)


def metrics(cold, idle, dem, e99, e95, idx=None):
    """Vectorized metrics; idx (B x n) resamples, None = point estimate."""
    if idx is None:
        idx = np.arange(len(cold))[None, :]
    c, i, d = cold[idx], idle[idx], dem[idx]
    m99, m95 = e99[idx], e95[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(request_sla=1 - c.sum(1) / d.sum(1),
                    extreme_sla=np.where(m99.any(1), 1 - (c * m99).sum(1) / (d * m99).sum(1), np.nan),
                    extreme_sla_p95=np.where(m95.any(1), 1 - (c * m95).sum(1) / (d * m95).sum(1), np.nan),
                    total_cost=(10 * c + i).sum(1), cold_units=c.sum(1), cold_start_rate=(c > 0).mean(1))


ci_rows, pair_rows, fails = [], [], []
for ds in DATASETS:
    S = {m: load_series(ds, m) for m in MODELS}
    n = len(S["TCN"]["actual"])
    for block in BLOCKS:
        idx = circ_blocks(n, block, np.random.default_rng([SEED, block, len(ds)]))
        for m in MODELS:
            s = S[m]
            Kc, Kv = fit_consistent(s["eps_tr"])[0]["cvar_z"], s["evt_static"]["cvar_z"]
            preds = {"C0_no_buffer": s["pred"], "C1_static_gaussian": s["pred"] + s["sigma_train"] * K_GAUSS_99,
                     "C2_dynamic_gaussian": s["pred"] + s["sig_dyn"] * K_GAUSS_99,
                     "C3_static_evt": s["pred"] + s["sigma_train"] * Kv,
                     "C4_v12_dynamic_evt": s["pred"] + s["sig_dyn"] * Kv, C4: s["pred"] + s["sig_dyn"] * Kc}
            steps, boot = {}, {}
            for cid, pr in preds.items():
                cold, idle = per_step(pr, s["actual"])
                steps[cid] = (cold, idle)
                pt = {k: float(v[0]) for k, v in metrics(cold, idle, s["actual"], s["ext99"], s["ext95"]).items()}
                if block == BLOCKS[0]:
                    ref = ABL[(ABL.dataset == ds) & (ABL.model == m) & (ABL.condition == cid)].iloc[0]
                    if not all(np.isclose(pt[k], ref[k], rtol=1e-12) for k in pt):
                        fails.append((ds, m, cid))
                bm = metrics(cold, idle, s["actual"], s["ext99"], s["ext95"], idx)
                boot[cid] = bm
                for k, v in bm.items():
                    ok = v[~np.isnan(v)]
                    ci_rows.append(dict(dataset=ds, model=m, condition=cid, block=block, metric=k, point=pt[k],
                                        lo=float(np.percentile(ok, 2.5)), hi=float(np.percentile(ok, 97.5)),
                                        boot_sd=float(ok.std(ddof=1)), n_valid=int(len(ok))))
            for x in PAIRS:
                for k in boot[C4]:
                    dlt = boot[C4][k] - boot[x][k]
                    ok = dlt[~np.isnan(dlt)]
                    pt_d = [r for r in ci_rows if r["dataset"] == ds and r["model"] == m and r["block"] == block
                            and r["metric"] == k]
                    p4 = next(r["point"] for r in pt_d if r["condition"] == C4)
                    px = next(r["point"] for r in pt_d if r["condition"] == x)
                    row = dict(dataset=ds, model=m, comparison=f"C4 - {x}", block=block, metric=k, diff=p4 - px,
                               lo=float(np.percentile(ok, 2.5)), hi=float(np.percentile(ok, 97.5)),
                               share_positive=float((ok > 0).mean()), n_valid=int(len(ok)))
                    if k == "total_cost":
                        c4c = 10 * steps[C4][0] + steps[C4][1]
                        cxc = 10 * steps[x][0] + steps[x][1]
                        d = c4c - cxc
                        row["wilcoxon_p"] = float(wilcoxon(d[d != 0]).pvalue) if (d != 0).sum() > 10 else np.nan
                    pair_rows.append(row)
    print(f"{ds}: done", flush=True)

pd.DataFrame(ci_rows).to_csv(OUT / "bootstrap_ci.csv", index=False)
pd.DataFrame(pair_rows).to_csv(OUT / "paired_differences.csv", index=False)
print("GATE point estimates == Phase 2 ablation:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
