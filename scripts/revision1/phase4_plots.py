"""Revision 1 / Phase 4 figures.

  graphs/revision1/phase4/comparators_tcn.png   cost vs 1 - SLA for RiskAware(TCN)-based comparators:
      Phase 2 static/dynamic sigma frontiers (grey), and each method's level curve (alpha grid):
      EVT-CVaR (fixed), split conformal (abs / normalized), ACI, CQR, Quantile-TCN points, static Pq points.
  graphs/revision1/phase4/regions_xi_selection.png  per set: fixed-method xi (TCN) and dynamic-vs-static
      matched-SLA cost difference against the deployment residual-volatility ratio.
Run from repo root:  py -3.11 scripts/revision1/phase4_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "results/revision1/phase4_baselines"
RG = ROOT / "results/revision1/phase4_regions"
OUT = ROOT / "graphs/revision1/phase4"
OUT.mkdir(parents=True, exist_ok=True)
C = pd.read_csv(B / "comparators.csv")
ST = pd.read_csv(B / "static_baselines.csv")
FK = pd.read_csv(ROOT / "results/revision1/phase2_frontier/frontier_K.csv")
TXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False})
# categorical slots 1-6 (validated palette order), shapes as secondary encoding
STY = {"EVT_C4": ("#257de0", "o", "EVT-CVaR (fixed)"), "SCP_norm": ("#00b894", "^", "split conformal, σ-normalized"),
       "SCP_abs": ("#f47230", "s", "split conformal, absolute"), "ACI_norm": ("#ee7fac", "v", "ACI (γ=0.005)"),
       "CQR(QTCN0.99)": ("#f2a600", "D", "CQR on Quantile-TCN(0.99)")}
DSL = {"azure": "Azure", "huawei_combined": "Huawei (combined)"}

fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
for i, ds in enumerate(["azure", "huawei_combined"]):
    for j, (col, lab) in enumerate([("extreme_sla", "extreme SLA (P99 set)"), ("request_sla", "request SLA")]):
        ax = axes[i, j]
        for st, ls in [("static", ":"), ("dynamic", "-")]:
            g = FK[(FK.dataset == ds) & (FK.model == "TCN") & (FK.sigma == st) & (FK.K > 0.5)].sort_values("K")
            ax.plot((1 - g[col]).clip(lower=1e-6), g.total_cost / 1e6, color="#b0b0b0", lw=2.2, ls=ls, zorder=1)
        for meth, (c, mk, _) in STY.items():
            g = C[(C.dataset == ds) & (C.model == "TCN") & (C.method == meth)].sort_values("level")
            if g.empty:
                continue
            ax.plot((1 - g[col]).clip(lower=1e-6), g.total_cost / 1e6, color=c, lw=1.4, marker=mk, ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3)
            a99 = g[np.isclose(g.level, 0.99)]
            ax.plot((1 - a99[col]).clip(lower=1e-6), a99.total_cost / 1e6, marker=mk, ms=10, color=c,
                    markeredgecolor="#222222", markeredgewidth=1.0, ls="none", zorder=4)
        q = C[(C.dataset == ds) & (C.method == "QTCN")]
        ax.plot((1 - q[col]).clip(lower=1e-6), q.total_cost / 1e6, marker="X", ms=9, color="#008a17", ls="none",
                markeredgecolor="white", zorder=4)
        s = ST[(ST.dataset == ds) & ST.model.str.startswith("Static_P")]
        ax.plot((1 - s[col]).clip(lower=1e-6), s.total_cost / 1e6, marker="P", ms=9, color="#555555", ls="none", zorder=4)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ev = C[(C.dataset == ds) & (C.model == "TCN") & (C.method == "EVT_C4")]
        top = float(ev[ev.level <= 0.995].total_cost.max()) / 1e6 * 1.15
        ax.set_ylim(0, top)
        vis = C[(C.dataset == ds) & (C.model == "TCN") & (C.total_cost / 1e6 <= top) & (C[col] < 1)]
        gap = 1 - vis[col]
        ax.set_xlim(float(gap.max()) * 1.5, float(gap.min()) / 1.5)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_title(f"{DSL[ds]} · TCN base · {lab}", fontsize=9.5, color=TXT)
        ax.set_xlabel(f"1 − {lab}  (log, better →)")
        ax.set_ylabel("total cost at 10:1 (M)")
h = [Line2D([], [], color="#b0b0b0", lw=2.2, ls="-", label="dynamic-σ frontier"),
     Line2D([], [], color="#b0b0b0", lw=2.2, ls=":", label="static-σ frontier")]
h += [Line2D([], [], color=c, marker=mk, lw=1.4, label=lab) for c, mk, lab in STY.values()]
h += [Line2D([], [], color="#008a17", marker="X", ls="none", ms=8, label="Quantile-TCN τ∈{.95,.99,.995}"),
      Line2D([], [], color="#555555", marker="P", ls="none", ms=8, label="Static P90/P95/P99/P99.9"),
      Line2D([], [], color="#888888", marker="o", ls="none", ms=9, markeredgecolor="#222222", label="α = 0.99 point")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False)
fig.suptitle("Comparators on the same simulator: each curve traces its method's target level α ∈ [0.90, 0.9995]",
             fontsize=10, color=TXT)
fig.tight_layout(rect=[0, 0.1, 1, 0.96])
fig.savefig(OUT / "comparators_tcn.png", dpi=200)
plt.close(fig)

# ---- regions: xi and the selection evidence
E = pd.read_csv(RG / "region_evt.csv")
M = pd.read_csv(RG / "region_matched.csv")
X = M[M.target_metric == "request_sla"].merge(E, on=["dataset", "model"])
fig, ax = plt.subplots(figsize=(6.4, 4.4))
cols = {"azure": "#257de0", "huawei_combined": "#f47230", "huawei_R1": "#00b894", "huawei_R2": "#f2a600",
        "huawei_R3": "#ee7fac", "huawei_R4": "#008a17", "huawei_R5": "#6a4ce2"}
for ds, g in X.groupby("dataset"):
    ax.scatter(g.sigma_ratio, 100 * g.dynamic_vs_static, s=42, color=cols[ds], edgecolor="white", linewidth=0.8,
               label=ds.replace("huawei_", "Huawei ").replace("azure", "Azure").replace("combined", "combined"), zorder=3)
ax.axhline(0, color="#999999", lw=1)
ax.axvline(1, color="#cccccc", lw=0.8, ls="--")
ax.set_xlabel("deployment residual volatility / σ_train  (not observable ex ante)")
ax.set_ylabel("cost of dynamic vs static σ at matched\nrequest SLA (%)   ← dynamic cheaper")
ax.grid(True, color=GRID, lw=0.6)
ax.legend(frameon=False, fontsize=7.5, ncol=2)
ax.set_title("Dynamic σ pays when residual volatility shifts (5 models × 7 sets)", fontsize=9.5, color=TXT)
fig.tight_layout()
fig.savefig(OUT / "regions_selection.png", dpi=200)
plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
