"""Revision 1 / Phase 2: fixed method (A2-ii) headline results, ablation, cost-SLA frontiers, cost ratios.

Arithmetic path on cached base predictions (results/revision1/phase1_calibration/base_preds),
replicating the frozen simulator. Gates (exit 1 if any fails):
  G1  v12 RiskAware(m) re-simulation == results/phase2/<ds>/comparison.csv (cost, SLAs, cold-start rate)
      and P99 extreme mask == stored diagnostics is_extreme;
  G2  Azure C0-C3 (Reactive, TCN) == results/phase4/azure/summary.csv;
  G3  consistent CVaR_z(0.99) == Phase 1 dynamic_consist EVT K_ES (cross-check);
  G4  RiskAwareConsistentModel full fit+predict (class path, non-TCN models) == arithmetic path.

Outputs: results/revision1/phase2_frontier/
  headline.csv        per dataset x model: base / RiskAware v12 / RiskAwareC (fixed) at alpha=0.99 (+ EVT params)
  ablation.csv        C0, C1, C2, C3, C4_v12, C4 (fixed) for all models, both datasets, cost at 5/10/20/50:1
  frontier_alpha.csv  alpha sweep: sigma in {static, dynamic} x method in {EVT, Gaussian, Empirical, EVT_v12}
  frontier_K.csv      dense K grid (0..20 step 0.05) per sigma type: the frontier curve itself
  matched.csv         cost at matched extreme SLA (static vs dynamic) and alpha needed per method for <=1% cold-start rate
  gates.json
Run from repo root:  py -3.11 scripts/revision1/phase2_frontier.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import (DATASETS, MODELS, K_GAUSS_99, load_series, simulate, evt_K, gauss_K, emp_K,  # noqa: E402
                       fit_consistent)

OUT = ROOT / "results/revision1/phase2_frontier"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = [0.90, 0.95, 0.975, 0.985, 0.99, 0.995, 0.9975, 0.999, 0.9995, 0.9999, 0.99997]
RATIOS = [5, 10, 20, 50]
K_GRID = np.round(np.arange(0, 20.0001, 0.05), 2)
TARGETS = {"azure": {"extreme_sla": [0.99, 0.995, 0.999], "request_sla": [0.999, 0.9995, 0.9999]},
           "huawei_combined": {"extreme_sla": [0.90, 0.93, 0.95], "request_sla": [0.99, 0.995, 0.997]}}
gates, S, FIT = [], {}, {}


def gate(name, ok, detail=""):
    gates.append(dict(name=name, ok=bool(ok), detail=detail))


for ds in DATASETS:
    for m in MODELS:
        s = load_series(ds, m)
        S[ds, m] = s
        FIT[ds, m] = fit_consistent(s["eps_tr"])

# ---------------- G1, G2, G3
P1 = pd.read_csv(ROOT / "results/revision1/phase1_calibration/calibration_long.csv")
p4 = pd.read_csv(ROOT / "results/phase4/azure/summary.csv")
for ds, (_, p2) in DATASETS.items():
    comp = pd.read_csv(p2 / "comparison.csv").set_index("model")
    for m in MODELS:
        s = S[ds, m]
        r = simulate(s["pred"] + s["sig_dyn"] * s["evt_static"]["cvar_z"], s["actual"], s["ext99"])
        ref = comp.loc[f"RiskAware({m})"]
        ok = all(np.isclose(r[k], ref[k], rtol=1e-12, atol=1e-12) for k in
                 ["total_cost", "request_sla", "extreme_sla", "cold_start_rate"])
        mask = pd.read_csv(p2 / f"RiskAware({m})_diagnostics.csv")["is_extreme"].to_numpy(bool)
        gate(f"G1 {ds}/{m}", ok and np.array_equal(mask, s["ext99"]), f"cost {r['total_cost']:.0f} vs {ref.total_cost:.0f}")
        k_p1 = P1[(P1.dataset == ds) & (P1.model == m) & (P1.variant == "dynamic_consist") & (P1.method == "EVT")
                  & np.isclose(P1.alpha, 0.99)].K_ES.iloc[0]
        gate(f"G3 {ds}/{m}", abs(FIT[ds, m][0]["cvar_z"] - k_p1) < 1e-9, f"{FIT[ds, m][0]['cvar_z']:.6f} vs {k_p1:.6f}")
for m in ["Reactive", "TCN"]:
    s = S["azure", m]
    c = {"C0_no_buffer": s["pred"], "C1_static_gaussian": s["pred"] + s["sigma_train"] * K_GAUSS_99,
         "C2_dynamic_gaussian": s["pred"] + s["sig_dyn"] * K_GAUSS_99,
         "C3_static_evt": s["pred"] + s["sigma_train"] * s["evt_static"]["cvar_z"]}
    for cid, pr in c.items():
        r = simulate(pr, s["actual"], s["ext99"])
        ref = p4[(p4.condition_id == cid) & (p4.model == m)].iloc[0]
        ok = all(np.isclose(r[k], ref[k], rtol=1e-12, atol=1e-12) for k in ["total_cost", "request_sla", "extreme_sla"])
        gate(f"G2 {cid}/{m}", ok, f"cost {r['total_cost']:.0f} vs {ref.total_cost:.0f}")

# ---------------- G4: class path
sys.path.insert(0, str(ROOT))
from models.risk_aware_consistent import RiskAwareConsistentModel  # noqa: E402
from models.reactive import ReactiveModel  # noqa: E402
from models.forecast_only import ForecastOnlyModel  # noqa: E402
from models.seasonal_naive import SeasonalNaiveModel  # noqa: E402
from models.linear_seasonal import LinearSeasonalModel  # noqa: E402
CLS = {"Reactive": ReactiveModel, "Forecast_Only": ForecastOnlyModel, "Seasonal_Naive": SeasonalNaiveModel,
       "Linear_Seasonal": LinearSeasonalModel}
for ds, (data_dir, _) in DATASETS.items():
    tr = pd.read_csv(data_dir / "train.csv", parse_dates=["timestamp"])
    te = pd.read_csv(data_dir / "test.csv", parse_dates=["timestamp"])
    for m, cls in CLS.items():
        ram = RiskAwareConsistentModel(cls())
        with contextlib.redirect_stdout(io.StringIO()):
            ram.fit(tr)
            pr = ram.predict(te.drop(columns=["concurrency"]))
        s = S[ds, m]
        arith = s["pred"] + s["sig_dyn"] * FIT[ds, m][0]["cvar_z"]
        d = float(np.max(np.abs(pr - arith)))
        gate(f"G4 {ds}/{m}", d <= 1e-6 * float(np.max(np.abs(arith))) and abs(ram.cvar_z - FIT[ds, m][0]["cvar_z"]) < 1e-12,
             f"max abs diff {d:.2e}")

# ---------------- headline + ablation
head, abl = [], []
for (ds, m), s in S.items():
    pc, zc = FIT[ds, m]
    Kc, Kv = pc["cvar_z"], s["evt_static"]["cvar_z"]
    confs = {"C0_no_buffer": (s["pred"], 0.0), "C1_static_gaussian": (s["pred"] + s["sigma_train"] * K_GAUSS_99, K_GAUSS_99),
             "C2_dynamic_gaussian": (s["pred"] + s["sig_dyn"] * K_GAUSS_99, K_GAUSS_99),
             "C3_static_evt": (s["pred"] + s["sigma_train"] * Kv, Kv),
             "C4_v12_dynamic_evt": (s["pred"] + s["sig_dyn"] * Kv, Kv),
             "C4_dynamic_evt_consistent": (s["pred"] + s["sig_dyn"] * Kc, Kc)}
    for cid, (pr, K) in confs.items():
        r = simulate(pr, s["actual"], s["ext99"], s["ext95"])
        row = dict(dataset=ds, model=m, condition=cid, K=K, **r)
        for q in RATIOS:
            row[f"cost_r{q}"] = q * r["cold_units"] + r["idle_units"]
        abl.append(row)
        if cid in ("C0_no_buffer", "C4_v12_dynamic_evt", "C4_dynamic_evt_consistent"):
            lab = {"C0_no_buffer": "base", "C4_v12_dynamic_evt": "RiskAware_v12",
                   "C4_dynamic_evt_consistent": "RiskAwareC"}[cid]
            h = dict(dataset=ds, model=m, config=lab, K=K, **r)
            if lab == "RiskAwareC":
                h.update(xi=pc["xi"], beta=pc["beta"], u=pc["threshold_u"], n_exceed=pc.get("n_exceedances"),
                         var_z=pc["var"])
            elif lab == "RiskAware_v12":
                h.update(xi=s["evt_static"]["xi"], beta=s["evt_static"]["beta"], u=s["evt_static"]["threshold_u"],
                         var_z=s["evt_static"]["var"])
            head.append(h)
pd.DataFrame(head).to_csv(OUT / "headline.csv", index=False)

# Gaussian-equivalent alpha: the alpha at which phi(Phi^-1(a))/(1-a) equals each EVT multiplier
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import norm  # noqa: E402
_kg = lambda a: norm.pdf(norm.ppf(a)) / (1 - a)  # noqa: E731
HE = pd.DataFrame(head)
HE = HE[HE.config != "base"][["dataset", "model", "config", "K"]].copy()
HE["gauss_alpha_equiv"] = [brentq(lambda a, K=K: _kg(a) - K, 0.5, 1 - 1e-15) for K in HE.K]
HE["one_minus_gauss_alpha"] = 1 - HE.gauss_alpha_equiv
HE.to_csv(OUT / "gaussian_equivalent_alpha.csv", index=False)
pd.DataFrame(abl).to_csv(OUT / "ablation.csv", index=False)

# break-even cold:idle ratio r* at which each buffered condition costs the same as no buffer (C0)
AB, be = pd.DataFrame(abl), []
for (ds, m), g in AB.groupby(["dataset", "model"]):
    g = g.set_index("condition")
    c0 = g.loc["C0_no_buffer"]
    be.append(dict(dataset=ds, model=m, **{c: (g.loc[c, "idle_units"] - c0.idle_units) / (c0.cold_units - g.loc[c, "cold_units"])
                                           for c in g.index if c != "C0_no_buffer"}))
pd.DataFrame(be).to_csv(OUT / "breakeven_ratio_vs_C0.csv", index=False)

# ---------------- frontier
fa, fk = [], []
for (ds, m), s in S.items():
    pc, zc = FIT[ds, m]
    sig = {"static": np.full(len(s["pred"]), s["sigma_train"]), "dynamic": s["sig_dyn"]}
    meths = {"static": {"EVT": lambda a: evt_K(s["evt_static"], a), "Gaussian": gauss_K,
                        "Empirical": lambda a: emp_K(s["z_static"], a)},
             "dynamic": {"EVT": lambda a: evt_K(pc, a), "Gaussian": gauss_K,
                         "Empirical": lambda a: emp_K(zc, a), "EVT_v12": lambda a: evt_K(s["evt_static"], a)}}
    for st, mm in meths.items():
        for meth, f in mm.items():
            for a in ALPHAS:
                kv, K = f(a)
                fa.append(dict(dataset=ds, model=m, sigma=st, method=meth, alpha=a, K_VaR=kv, K=K,
                               **simulate(s["pred"] + sig[st] * K, s["actual"], s["ext99"], s["ext95"])))
        for K in K_GRID:
            fk.append(dict(dataset=ds, model=m, sigma=st, K=K,
                           **simulate(s["pred"] + sig[st] * K, s["actual"], s["ext99"], s["ext95"])))
FA, FK = pd.DataFrame(fa), pd.DataFrame(fk)
FA.to_csv(OUT / "frontier_alpha.csv", index=False)
FK.to_csv(OUT / "frontier_K.csv", index=False)

# ---------------- matched comparisons
mt = []
for (ds, m), g in FK.groupby(["dataset", "model"]):
    tg = TARGETS[ds]
    for target_col, targets in [("extreme_sla", tg["extreme_sla"]), ("request_sla", tg["request_sla"])]:
        for tgt in targets:
            row = dict(dataset=ds, model=m, kind=f"min cost s.t. {target_col} >= {tgt}")
            for st in ["static", "dynamic"]:
                ok = g[(g.sigma == st) & (g[target_col] >= tgt)]
                row[f"{st}_cost"] = float(ok.total_cost.min()) if len(ok) else np.nan
                row[f"{st}_K"] = float(ok.loc[ok.total_cost.idxmin(), "K"]) if len(ok) else np.nan
            row["dynamic_vs_static"] = row["dynamic_cost"] / row["static_cost"] - 1
            mt.append(row)
    for st in ["static", "dynamic"]:
        sub = FA[(FA.dataset == ds) & (FA.model == m) & (FA.sigma == st)]
        row = dict(dataset=ds, model=m, kind=f"smallest alpha with cold_start_rate <= 0.01 ({st})")
        for meth, gm in sub.groupby("method"):
            ok = gm[gm.cold_start_rate <= 0.01].sort_values("alpha")
            row[f"{meth}_alpha"] = float(ok.alpha.iloc[0]) if len(ok) else np.nan
            row[f"{meth}_cost"] = float(ok.total_cost.iloc[0]) if len(ok) else np.nan
        mt.append(row)
pd.DataFrame(mt).to_csv(OUT / "matched.csv", index=False)

n_ok = sum(g["ok"] for g in gates)
(OUT / "gates.json").write_text(json.dumps(dict(passed=n_ok, total=len(gates), gates=gates), indent=2))
for g in gates:
    if not g["ok"]:
        print("FAIL", g)
print(f"Gates: {n_ok}/{len(gates)}")
sys.exit(0 if n_ok == len(gates) else 1)
