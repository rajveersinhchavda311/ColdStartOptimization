"""Revision 1 / Phase 3 (step C): seed variability of TCN results (10 seeds x Azure, Huawei combined).

For every seed's base predictions (phase3_train_seeds.py): forecast error, conditions C0, C1, C2, C3,
C4_v12 (sigma_train-standardized fit) and C4 (fixed, consistent fit), EVT parameters of both fits, and
the alpha=0.99 VaR exceedance rate of the consistent fit on test (calibration across seeds).
Summary: mean, sd, min, max and 95% t-interval over seeds.

Gate: seed 42 reproduces Phase 2 ablation.csv (all TCN conditions) and the stored v12 CVaR_z / xi.
Outputs: results/revision1/phase3_stats/seed_runs.csv, seed_summary.csv
Run from repo root:  py -3.11 scripts/revision1/phase3_seed_stats.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import (DATASETS, K_GAUSS_99, W, deployed_sigma, evt_K, fit_consistent, quiet_evt,  # noqa: E402
                       simulate)

SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
CACHE = ROOT / "results/revision1/phase1_calibration/base_preds"
SEEDDIR = ROOT / "results/revision1/phase3_seeds/base_preds"
OUT = ROOT / "results/revision1/phase3_stats"
ABL = pd.read_csv(ROOT / "results/revision1/phase2_frontier/ablation.csv")

rows, fails = [], []
for ds, (data_dir, p2) in DATASETS.items():
    c = np.load(CACHE / ds / "TCN.npz")
    tr_conc = pd.read_csv(data_dir / "train.csv", usecols=["concurrency"])["concurrency"].to_numpy(np.float64)
    actual = c["test_actual"]
    e99, e95 = actual > np.percentile(tr_conc, 99), actual > np.percentile(tr_conc, 95)
    stored = json.loads((p2 / "evt_parameters.json").read_text())["RiskAware(TCN)"]
    for seed in SEEDS:
        d = np.load(SEEDDIR / ds / f"TCN_seed{seed}.npz")
        pred = d["test_pred"]
        eps_tr = c["train_actual"] - d["train_pred"]
        s_tr = float(np.std(eps_tr))
        sig = deployed_sigma(pred, c["test_lag1"], s_tr)
        pv = quiet_evt(eps_tr / s_tr)
        pc, _ = fit_consistent(eps_tr)
        conds = {"C0_no_buffer": pred, "C1_static_gaussian": pred + s_tr * K_GAUSS_99,
                 "C2_dynamic_gaussian": pred + sig * K_GAUSS_99, "C3_static_evt": pred + s_tr * pv["cvar_z"],
                 "C4_v12_dynamic_evt": pred + sig * pv["cvar_z"],
                 "C4_dynamic_evt_consistent": pred + sig * pc["cvar_z"]}
        err = actual - pred
        var99 = evt_K(pc, 0.99)[0]
        base = dict(dataset=ds, seed=seed, mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
                    sigma_train=s_tr, xi_v12=pv["xi"], cvar_v12=pv["cvar_z"], xi_fixed=pc["xi"],
                    cvar_fixed=pc["cvar_z"], var_exc_rate_fixed_099=float(((err / sig) > var99).mean()))
        for cid, pr in conds.items():
            r = simulate(pr, actual, e99, e95)
            rows.append(dict(base, condition=cid, **r))
            if seed == 42:
                ref = ABL[(ABL.dataset == ds) & (ABL.model == "TCN") & (ABL.condition == cid)].iloc[0]
                if not all(np.isclose(r[k], ref[k], rtol=1e-12) for k in r):
                    fails.append((ds, cid))
        if seed == 42 and not (abs(pv["cvar_z"] - stored["cvar_z"]) < 1e-9 and abs(pv["xi"] - stored["xi"]) < 1e-9):
            fails.append((ds, "stored v12 EVT"))

R = pd.DataFrame(rows)
R.to_csv(OUT / "seed_runs.csv", index=False)
vals = ["total_cost", "request_sla", "extreme_sla", "extreme_sla_p95", "cold_start_rate", "mae", "rmse",
        "xi_v12", "cvar_v12", "xi_fixed", "cvar_fixed", "var_exc_rate_fixed_099"]
summ = []
for (ds, cid), g in R.groupby(["dataset", "condition"]):
    for v in vals:
        x = g[v].to_numpy()
        n, mu, sd = len(x), float(x.mean()), float(x.std(ddof=1))
        h = float(tdist.ppf(0.975, n - 1) * sd / np.sqrt(n))
        summ.append(dict(dataset=ds, condition=cid, metric=v, n_seeds=n, mean=mu, sd=sd, ci_lo=mu - h, ci_hi=mu + h,
                         min=float(x.min()), max=float(x.max()), seed42=float(g[g.seed == 42][v].iloc[0])))
pd.DataFrame(summ).to_csv(OUT / "seed_summary.csv", index=False)
print("GATE seed 42 == Phase 2 ablation & stored EVT:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
