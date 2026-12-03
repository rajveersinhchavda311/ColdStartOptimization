"""Revision 1 / Phase 2 figures (reads results/revision1/phase2_frontier/).

  graphs/revision1/phase2/frontier_extreme_sla.png   cost vs 1 - extreme SLA (P99 set)
  graphs/revision1/phase2/frontier_request_sla.png   cost vs 1 - request SLA
  graphs/revision1/phase2/frontier_extreme_sla_p95.png  cost vs 1 - extreme SLA (P95 set)

Each panel: the frontier traced by K for static sigma and dynamic sigma (curves),
and the alpha = 0.99 operating point each method chooses on it (markers).
EVT/Gaussian/Empirical under the same sigma lie on the SAME curve by construction:
they differ only in where alpha = 0.99 lands.
Run from repo root:  py -3.11 scripts/revision1/phase2_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/revision1/phase2_frontier"
OUT = ROOT / "graphs/revision1/phase2"
OUT.mkdir(parents=True, exist_ok=True)
FK = pd.read_csv(RES / "frontier_K.csv")
FA = pd.read_csv(RES / "frontier_alpha.csv")
COL = {"dynamic": "#257de0", "static": "#f47230"}
MK = {"EVT": ("o", "EVT (fixed, consistent σ)"), "Gaussian": ("s", "Gaussian"), "Empirical": ("^", "Empirical"),
      "EVT_v12": ("D", "EVT, original fit (σ_train)")}
TXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False})
PANELS = [("azure", "TCN"), ("azure", "Reactive"), ("huawei_combined", "TCN"), ("huawei_combined", "Reactive")]
DSL = {"azure": "Azure", "huawei_combined": "Huawei (combined)"}
UNIT = {"azure": (1e6, "M"), "huawei_combined": (1e6, "M")}


def fig_for(col, label, fname):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    for ax, (ds, m) in zip(axes.flat, PANELS):
        sc, un = UNIT[ds]
        for st in ["static", "dynamic"]:
            g = FK[(FK.dataset == ds) & (FK.model == m) & (FK.sigma == st) & (FK.K > 0)].sort_values("K")
            x = (1 - g[col]).clip(lower=1e-7)
            ax.plot(x, g.total_cost / sc, color=COL[st], lw=2, zorder=2, label=f"{st} σ frontier")
            for meth, (mk, _) in MK.items():
                p = FA[(FA.dataset == ds) & (FA.model == m) & (FA.sigma == st) & (FA.method == meth)
                       & np.isclose(FA.alpha, 0.99)]
                if p.empty:
                    continue
                ax.plot((1 - p[col]).clip(lower=1e-7), p.total_cost / sc, marker=mk, ms=8, ls="none",
                        color=COL[st], markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.grid(True, color=GRID, lw=0.6, which="major")
        ax.set_title(f"{DSL[ds]} · {m}", fontsize=9.5, color=TXT)
        ax.set_xlabel(f"1 − {label}  (log, better →)")
        ax.set_ylabel(f"total cost at 10:1 ({un})")
        b = FA[(FA.dataset == ds) & (FA.model == m)]
        top = float(b[b.alpha <= 0.995].total_cost.max()) / sc * 1.1
        vis = FK[(FK.dataset == ds) & (FK.model == m) & (FK.total_cost / sc <= top) & (FK[col] < 1) & (FK.K >= 1)]
        gap = 1 - vis[col]
        ax.set_xlim(float(gap.max()) * 1.3, float(gap.min()) / 1.5)
        ax.set_ylim(0, top)
        if ds == "azure" and col == "extreme_sla":
            ax.text(0.98, 0.04, "curves end where SLA = 1 on the 26-step extreme set",
                    transform=ax.transAxes, ha="right", fontsize=7.5, color="#777777")
    handles = [Line2D([], [], color=COL["static"], lw=2, label="static σ (σ_train), traced by K"),
               Line2D([], [], color=COL["dynamic"], lw=2, label="dynamic σ_t (W=30), traced by K")]
    handles += [Line2D([], [], marker=mk, color="#555555", ls="none", ms=7, label=f"α = 0.99: {lab}")
                for mk, lab in MK.values()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"Cost vs {label}: one frontier per σ type; methods differ only in where α = 0.99 lands",
                 fontsize=10, color=TXT)
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    fig.savefig(OUT / fname, dpi=200)
    plt.close(fig)


fig_for("extreme_sla", "extreme SLA (P99 set)", "frontier_extreme_sla.png")
fig_for("request_sla", "request SLA", "frontier_request_sla.png")
fig_for("extreme_sla_p95", "extreme SLA (P95 set)", "frontier_extreme_sla_p95.png")
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
