"""Revision 1 / Phase 5 figure: daily CVaR_z(0.99) under each recalibration variant (TCN base) and the
matched-SLA cost of each variant relative to the frozen fit (all 35 model x set cases).
Run from repo root:  py -3.11 scripts/revision1/phase5_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision1/phase5_shift"
OUT = ROOT / "graphs/revision1/phase5"
OUT.mkdir(parents=True, exist_ok=True)
P = pd.read_csv(R / "cvar_path.csv")
M = pd.read_csv(R / "matched.csv")
TXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False})
STY = {"frozen": ("#257de0", "o"), "trainval": ("#f47230", "s"), "roll7": ("#00b894", "^"),
       "roll14": ("#f2a600", "D"), "expanding": ("#ee7fac", "v")}
LAB = {"frozen": "frozen (train fit)", "trainval": "train+val fit", "roll7": "daily refit, 7-day window",
       "roll14": "daily refit, 14-day window", "expanding": "daily refit, expanding"}
SETS = [("azure", "Azure"), ("huawei_combined", "Huawei combined"), ("huawei_R1", "Huawei R1"), ("huawei_R4", "Huawei R4")]

fig = plt.figure(figsize=(11, 6.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
for i, (ds, lab) in enumerate(SETS):
    ax = fig.add_subplot(gs[i // 2, i % 2])
    for v, (c, mk) in STY.items():
        g = P[(P.dataset == ds) & (P.model == "TCN") & (P.variant == v)].sort_values("day")
        x = g.day.to_numpy()
        y = g.cvar_099.to_numpy()
        if len(x) == 1:
            n_days = int(P[(P.dataset == ds) & (P.variant == "roll7")].day.max())
            x, y = np.array([0, n_days]), np.repeat(y, 2)
        ax.step(x, y, where="post", color=c, lw=1.8, label=LAB[v])
        ax.plot(x[:len(g)], y[:len(g)], marker=mk, ls="none", color=c, ms=5, markeredgecolor="white")
    ax.set_title(f"{lab} · TCN", fontsize=9.5, color=TXT)
    ax.set_xlabel("test day (refit at day start)")
    ax.set_ylabel("CVaR_z(0.99)")
    ax.grid(True, color=GRID, lw=0.6)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
axr = fig.add_subplot(gs[:, 2])
x = M[M.target_metric == "extreme_sla"]
vs = ["trainval", "roll7", "roll14", "expanding"]
data = [100 * (x[v] / x.frozen - 1).dropna().to_numpy() for v in vs]
bp = axr.boxplot(data, vert=False, patch_artist=True, widths=0.55, medianprops=dict(color="#222222"))
for patch, v in zip(bp["boxes"], vs):
    patch.set_facecolor(STY[v][0])
    patch.set_alpha(0.75)
axr.set_yticks(range(1, len(vs) + 1))
axr.set_yticklabels([LAB[v] for v in vs])
axr.axvline(0, color="#999999", lw=1)
axr.set_xlabel("cost vs frozen fit (%),\nat matched extreme SLA\n← cheaper than frozen")
axr.set_title("All 35 model × set cases", fontsize=9.5, color=TXT)
axr.grid(True, axis="x", color=GRID, lw=0.6)
h, l = fig.axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
fig.suptitle("Recalibrating the tail under shift: CVaR_z paths and their matched-SLA cost", fontsize=10, color=TXT)
fig.tight_layout(rect=[0, 0.06, 1, 0.95])
fig.savefig(OUT / "recalibration.png", dpi=200)
plt.close(fig)
print("wrote recalibration.png")
