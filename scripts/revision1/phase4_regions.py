"""Revision 1 / Phase 4 (step D): full simulations for Huawei regions R1-R5 (fixes E2) and an
out-of-sample test of the Phase 2 selection criterion (dynamic sigma pays under drift).

Per region (base predictions from phase4_cache_regions.py, gate-verified against stored v12 EVT):
  * Phase-1 style unwrapped results for the 5 models + Static_P90;
  * RiskAware v12 and RiskAwareC (fixed) for the 5 models, with EVT parameters (xi) of both fits;
  * VaR(0.99) exceedance rate of the fixed fit on test (calibration);
  * drift indicator: test max / train P99 of demand, and sigma ratio std(test residual)/sigma_train;
  * matched comparison: min cost with static vs dynamic sigma to reach the request / extreme SLA that
    RiskAwareC attains at alpha = 0.99 (dense K grid 0..30 step 0.05).
Azure and Huawei combined are included as reference rows.
Outputs: results/revision1/phase4_regions/{region_results.csv, region_evt.csv, region_matched.csv}
Run from repo root:  py -3.11 scripts/revision1/phase4_regions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import (MODELS, BASE, ALL_PATHS, load_series, simulate, evt_K, fit_consistent,  # noqa: E402
                       quiet_evt)

OUT = ROOT / "results/revision1/phase4_regions"
OUT.mkdir(parents=True, exist_ok=True)
SETS = ["azure", "huawei_combined"] + [f"huawei_R{i}" for i in range(1, 6)]
K_GRID = np.round(np.arange(0, 30.0001, 0.05), 2)

res, evt, mt = [], [], []
DYN, TCN_TGT = {}, {}
for ds in SETS:
    data_dir, _ = ALL_PATHS[ds]
    tr = pd.read_csv(data_dir / "train.csv", usecols=["concurrency"])["concurrency"].to_numpy(np.float64)
    for m in MODELS + ["Static_P90"]:
        f = BASE / ds / f"{m}.npz"
        if m == "Static_P90":
            if not f.exists():
                continue
            d = np.load(f)
            act = d["test_actual"]
            r = simulate(d["test_pred"], act, act > np.percentile(tr, 99), act > np.percentile(tr, 95))
            res.append(dict(dataset=ds, model=m, config="base", **r))
            continue
        s = load_series(ds, m)
        pv = s["evt_static"]
        pc, _ = fit_consistent(s["eps_tr"])
        eps_te = s["actual"] - s["pred"]
        for cfg, pr in [("base", s["pred"]), ("RiskAware_v12", s["pred"] + s["sig_dyn"] * pv["cvar_z"]),
                        ("RiskAwareC", s["pred"] + s["sig_dyn"] * pc["cvar_z"])]:
            res.append(dict(dataset=ds, model=m, config=cfg, **simulate(pr, s["actual"], s["ext99"], s["ext95"])))
        evt.append(dict(dataset=ds, model=m, xi_v12=pv["xi"], cvar_v12=pv["cvar_z"], xi_fixed=pc["xi"],
                        cvar_fixed=pc["cvar_z"],
                        var_exc_099_fixed=float(((eps_te / s["sig_dyn"]) > evt_K(pc, 0.99)[0]).mean()),
                        drift_max_ratio=float(s["actual"].max() / np.percentile(tr, 99)),
                        sigma_ratio=float(np.std(eps_te) / s["sigma_train"]),
                        val_sigma_ratio=float(np.std(np.load(BASE / ds / f"{m}.npz")["val_actual"]
                                                     - np.load(BASE / ds / f"{m}.npz")["val_pred"]) / s["sigma_train"])))
        tgt = simulate(s["pred"] + s["sig_dyn"] * pc["cvar_z"], s["actual"], s["ext99"], s["ext95"])
        curves = {st: pd.DataFrame([dict(K=K, **simulate(s["pred"] + sg * K, s["actual"], s["ext99"], s["ext95"]))
                                    for K in K_GRID])
                  for st, sg in [("static", np.full(len(s["pred"]), s["sigma_train"])), ("dynamic", s["sig_dyn"])]}
        DYN[ds, m] = curves["dynamic"]
        if m == "TCN":
            TCN_TGT[ds] = tgt
        for col in ["request_sla", "extreme_sla", "extreme_sla_p95"]:
            r = dict(dataset=ds, model=m, target_metric=col, target=tgt[col], fixed_cost=tgt["total_cost"])
            for st, cv in curves.items():
                ok = cv[cv[col] >= tgt[col] - 1e-12]
                r[f"{st}_cost"] = float(ok.total_cost.min()) if len(ok) else np.nan
            r["dynamic_vs_static"] = r["dynamic_cost"] / r["static_cost"] - 1
            mt.append(r)
    print(f"{ds}: done", flush=True)

pd.DataFrame(res).to_csv(OUT / "region_results.csv", index=False)
pd.DataFrame(evt).to_csv(OUT / "region_evt.csv", index=False)
pd.DataFrame(mt).to_csv(OUT / "region_matched.csv", index=False)

# Base-model comparison at a COMMON target: min dynamic-sigma cost for each wrapped model to reach the
# SLA that RiskAwareC(TCN) attains at alpha = 0.99 (NaN = not reachable with K <= 30).
bm = []
for ds in SETS:
    for col in ["request_sla", "extreme_sla", "extreme_sla_p95"]:
        r = dict(dataset=ds, target_metric=col, target=TCN_TGT[ds][col])
        for m in MODELS:
            cv = DYN[ds, m]
            ok = cv[cv[col] >= TCN_TGT[ds][col] - 1e-12]
            r[m] = float(ok.total_cost.min()) if len(ok) else np.nan
        bm.append(r)
pd.DataFrame(bm).to_csv(OUT / "model_matched.csv", index=False)

# Selection-rule evaluation: can static-vs-dynamic be chosen ex ante? (34 = 7 sets x 5 models, per metric)
from scipy.stats import spearmanr  # noqa: E402
X = pd.DataFrame(mt).merge(pd.DataFrame(evt)[["dataset", "model", "drift_max_ratio", "sigma_ratio", "val_sigma_ratio"]],
                           on=["dataset", "model"])
rule = []
for tm, x in X.groupby("target_metric"):
    best = np.minimum(x.dynamic_cost, x.static_cost)
    base_r = dict(target_metric=tm, n=len(x),
                  regret_always_dynamic=float((x.dynamic_cost / best - 1).mean()),
                  regret_always_static=float((x.static_cost / best - 1).mean()),
                  share_dynamic_cheaper=float((x.dynamic_vs_static < 0).mean()))
    for ind in ["drift_max_ratio", "sigma_ratio", "val_sigma_ratio"]:
        r = dict(base_r, indicator=ind, spearman=float(spearmanr(x[ind], x.dynamic_vs_static)[0]),
                 ex_ante=ind == "val_sigma_ratio")
        for j, thr in enumerate([1.5, 2.0, 3.0] if ind == "drift_max_ratio" else [1.05, 1.1, 1.2]):
            pick = x[ind] > thr
            chosen = np.where(pick, x.dynamic_cost, x.static_cost)
            r[f"thr{j + 1}"] = thr
            r[f"regret_thr{j + 1}"] = float((chosen / best - 1).mean())
            r[f"accuracy_thr{j + 1}"] = float(((pick & (x.dynamic_vs_static < 0)) | (~pick & (x.dynamic_vs_static >= 0))).mean())
        rule.append(r)
pd.DataFrame(rule).to_csv(OUT / "selection_rule.csv", index=False)
