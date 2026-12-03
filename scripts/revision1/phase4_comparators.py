"""Revision 1 / Phase 4 (step C): baselines and uncertainty-aware comparators (R1.5, R2.14).

Datasets: Azure, Huawei combined. Same simulator (10:1, ceil provisioning), same splits.

Static baselines: Static P90 / P95 / P99 / P99.9 (constant = train percentile of demand);
RiskAware(Static P90) v12 and fixed ("demand-dispersion" buffer: residual = demand - P90).

Comparators around every base model, over a dense level grid alpha (target P(cold start) = 1 - alpha):
  EVT_C4      fixed method, pred + sigma_t * CVaR_z(alpha)                [reference]
  SCP_abs     split conformal, one-sided: pred + q,  q = conformal quantile of val residuals
  SCP_norm    split conformal on sigma-normalized val residuals: pred + sigma_t * q
  ACI_norm    adaptive conformal inference (Gibbs & Candes 2021) on normalized scores, gamma = 0.005;
              the miscoverage level is updated online from the realized cold start at t-1 (known via lag_1)
  QTCN        quantile TCN (pinball loss) at tau in {0.95, 0.99, 0.995} [TCN only; needs phase4_quantile_tcn.py]
  CQR         conformalized quantile regression on QTCN(0.99): q_hat + conformal quantile of (y - q_hat) on val
Conformal quantile: k = ceil((n+1) alpha)-th smallest score; if k > n the max score is used (flag capped=1).
sigma_t for test is the deployed rolling rule (warm-up sigma_train); validation sigma is the same rule
warmed with the last W training residuals.

Gate: Static P90 == results/phase1/<ds>/comparison.csv; EVT_C4 at alpha = 0.99 == Phase 2 headline RiskAwareC.
Outputs: results/revision1/phase4_baselines/static_baselines.csv, comparators.csv, matched.csv
Run from repo root:  py -3.11 scripts/revision1/phase4_comparators.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import (W, DATASETS, MODELS, BASE, ALL_PATHS, load_series, simulate, evt_K, fit_consistent,  # noqa: E402
                       deployed_sigma, quiet_evt)
from models.risk_aware_consistent import causal_rolling_sigma  # noqa: E402

OUT = ROOT / "results/revision1/phase4_baselines"
OUT.mkdir(parents=True, exist_ok=True)
QT = OUT / "quantile_tcn"
LEVELS = [0.90, 0.925, 0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.9925, 0.995, 0.9965, 0.9975, 0.9985,
          0.999, 0.9995]
GAMMA = 0.005
TARGETS = {"azure": {"extreme_sla": [0.99, 0.995, 0.999], "request_sla": [0.999, 0.9995, 0.9999]},
           "huawei_combined": {"extreme_sla": [0.90, 0.93, 0.95], "request_sla": [0.99, 0.995, 0.997]}}
P1 = {"azure": ROOT / "results/phase1/azure/comparison.csv",
      "huawei_combined": ROOT / "results/phase1/huawei/combined/comparison.csv"}
H2 = pd.read_csv(ROOT / "results/revision1/phase2_frontier/headline.csv")
fails = []


def conf_q(scores_sorted, a):
    n = len(scores_sorted)
    k = int(np.ceil((n + 1) * a))
    return (float(scores_sorted[-1]), 1) if k > n else (float(scores_sorted[k - 1]), 0)


def aci(pred, sig, actual, scores_sorted, a_target):
    """Online ACI on normalized scores; returns test predictions (bounds)."""
    n_cal = len(scores_sorted)
    miss = 1 - a_target
    a_t = miss
    out = np.empty(len(pred))
    for t in range(len(pred)):
        lvl = 1 - a_t
        if lvl >= 1:
            q = scores_sorted[-1]
        elif lvl <= 0:
            q = scores_sorted[0]
        else:
            q = scores_sorted[min(n_cal - 1, max(0, int(np.ceil((n_cal + 1) * lvl)) - 1))]
        out[t] = pred[t] + sig[t] * q
        err = float(actual[t] > np.ceil(out[t]))
        a_t = a_t + GAMMA * (miss - err)
    return out


def row(ds, model, method, level, pr, s, **kw):
    r = simulate(pr, s["actual"], s["ext99"], s["ext95"])
    return dict(dataset=ds, model=model, method=method, level=level, target_miss=1 - level, **kw, **r)


stat_rows, rows = [], []
for ds in DATASETS:
    data_dir, _ = ALL_PATHS[ds]
    tr_conc = pd.read_csv(data_dir / "train.csv", usecols=["concurrency"])["concurrency"].to_numpy(np.float64)
    p1 = pd.read_csv(P1[ds]).set_index("model")
    sref = load_series(ds, "TCN")  # actual / extreme masks are model-independent
    lag1 = np.load(BASE / ds / "TCN.npz")["test_lag1"]
    # ---------- static baselines
    for q in [90, 95, 99, 99.9]:
        c = float(np.percentile(tr_conc, q))
        r = simulate(np.full(len(sref["actual"]), c), sref["actual"], sref["ext99"], sref["ext95"])
        stat_rows.append(dict(dataset=ds, model=f"Static_P{q:g}", level=q / 100, **r))
        if q == 90:
            ref = p1.loc["Static_P90"]
            if not all(np.isclose(r[k], ref[k], rtol=1e-12) for k in ["total_cost", "request_sla", "extreme_sla"]):
                fails.append((ds, "Static_P90"))
    c90 = float(np.percentile(tr_conc, 90))
    eps_tr = tr_conc - c90
    s_tr = float(np.std(eps_tr))
    const = np.full(len(sref["actual"]), c90)
    sig = deployed_sigma(const, lag1, s_tr)
    for lab, p in [("RiskAware_v12(Static_P90)", quiet_evt(eps_tr / s_tr)),
                   ("RiskAwareC(Static_P90)", fit_consistent(eps_tr)[0])]:
        r = simulate(const + sig * p["cvar_z"], sref["actual"], sref["ext99"], sref["ext95"])
        stat_rows.append(dict(dataset=ds, model=lab, level=0.99, K=p["cvar_z"], xi=p["xi"], **r))

    # ---------- comparators
    for m in MODELS:
        s = load_series(ds, m)
        d = np.load(BASE / ds / f"{m}.npz")
        eps_va = d["val_actual"] - d["val_pred"]
        sig_va = causal_rolling_sigma(np.concatenate([s["eps_tr"][-W:], eps_va]), W)[W:]
        sc_abs, sc_norm = np.sort(eps_va), np.sort(eps_va / sig_va)
        pc = fit_consistent(s["eps_tr"])[0]
        for a in LEVELS:
            K = evt_K(pc, a)[1]
            rows.append(row(ds, m, "EVT_C4", a, s["pred"] + s["sig_dyn"] * K, s, K=K, capped=0))
            q, cap = conf_q(sc_abs, a)
            rows.append(row(ds, m, "SCP_abs", a, s["pred"] + q, s, K=q / s["sigma_train"], capped=cap))
            q, cap = conf_q(sc_norm, a)
            rows.append(row(ds, m, "SCP_norm", a, s["pred"] + s["sig_dyn"] * q, s, K=q, capped=cap))
            rows.append(row(ds, m, "ACI_norm", a, aci(s["pred"], s["sig_dyn"], s["actual"], sc_norm, a), s,
                            K=np.nan, capped=0))
        if m == "TCN" and (QT / ds / "QTCN_tau0.99.npz").exists():
            for tau in [0.95, 0.99, 0.995]:
                qp = np.load(QT / ds / f"QTCN_tau{tau}.npz")
                rows.append(row(ds, "TCN", "QTCN", tau, qp["test_pred"], s, K=np.nan, capped=0))
            qp = np.load(QT / ds / "QTCN_tau0.99.npz")
            sc_cqr = np.sort(d["val_actual"] - qp["val_pred"])
            for a in LEVELS:
                q, cap = conf_q(sc_cqr, a)
                rows.append(row(ds, "TCN", "CQR(QTCN0.99)", a, qp["test_pred"] + q, s, K=np.nan, capped=cap))
        h = H2[(H2.dataset == ds) & (H2.model == m) & (H2.config == "RiskAwareC")].iloc[0]
        e = [r for r in rows if r["dataset"] == ds and r["model"] == m and r["method"] == "EVT_C4" and r["level"] == 0.99][0]
        if not np.isclose(e["total_cost"], h.total_cost, rtol=1e-12):
            fails.append((ds, m, "EVT_C4 vs headline"))
    print(f"{ds}: done", flush=True)

ST, C = pd.DataFrame(stat_rows), pd.DataFrame(rows)
ST.to_csv(OUT / "static_baselines.csv", index=False)
C.to_csv(OUT / "comparators.csv", index=False)

# ---------- matched SLA: min cost along each method's level curve (plus Phase 2 sigma frontiers)
FK = pd.read_csv(ROOT / "results/revision1/phase2_frontier/frontier_K.csv")
mt = []
for (ds, m), g in C.groupby(["dataset", "model"]):
    for col, tg in TARGETS[ds].items():
        for t in tg:
            r = dict(dataset=ds, model=m, target=f"{col}>={t}")
            for meth, gm in g.groupby("method"):
                ok = gm[gm[col] >= t]
                r[meth] = float(ok.total_cost.min()) if len(ok) else np.nan
            for st in ["static", "dynamic"]:
                k = FK[(FK.dataset == ds) & (FK.model == m) & (FK.sigma == st) & (FK[col] >= t)]
                r[f"frontier_{st}"] = float(k.total_cost.min()) if len(k) else np.nan
            mt.append(r)
pd.DataFrame(mt).to_csv(OUT / "matched.csv", index=False)
print("GATES:", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
