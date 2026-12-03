"""Revision 1 / Phase 1 figures (reads calibration_long.csv, required_multipliers.csv).

  graphs/revision1/phase1/reliability_tcn.png
      realized VaR-exceedance rate vs nominal 1-alpha (log-log), TCN, with
      moving-block bootstrap 95% CI; rows = dataset, columns = standardization variant.
  graphs/revision1/phase1/multiplier_vs_required.png
      predicted K_ES (EVT / Gaussian / Empirical) at alpha=0.99 against the
      test-realized ES of z (required multiplier, 95% block-bootstrap CI), per series;
      panels = deployed vs consistent standardization.

Run from repo root:  py -3.11 scripts/revision1/phase1_plots.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/revision1/phase1_calibration"
OUT = ROOT / "graphs/revision1/phase1"
OUT.mkdir(parents=True, exist_ok=True)

STYLE = {"EVT": ("#257de0", "o"), "Gaussian": ("#f47230", "s"), "Empirical": ("#00b894", "^")}
VARIANTS = [("static", "Static σ (fit & apply σ_train)"),
            ("dynamic_deployed", "Dynamic, original fit\n(fit on σ_train, apply rolling σ_t)"),
            ("dynamic_consist", "Dynamic, consistent\n(fit & apply rolling σ_t)")]
DS = [("azure", "Azure"), ("huawei_combined", "Huawei (combined)")]
TXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TXT,
                     "xtick.color": TXT, "ytick.color": TXT, "axes.spines.top": False,
                     "axes.spines.right": False})

L = pd.read_csv(RES / "calibration_long.csv")
R = pd.read_csv(RES / "required_multipliers.csv")

# ---- Figure 1: reliability (TCN) ----
fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
for i, (ds, dsl) in enumerate(DS):
    for j, (var, varl) in enumerate(VARIANTS):
        ax = axes[i, j]
        lim = [6e-4, 0.4]
        ax.plot(lim, lim, color="#9c9c9c", lw=1, ls="--", zorder=1, label="perfect calibration")
        for k, (meth, (c, mk)) in enumerate(STYLE.items()):
            s = L[(L.dataset == ds) & (L.model == "TCN") & (L.variant == var) & (L.method == meth)].sort_values("alpha")
            x = s.nominal.to_numpy() * (1 + 0.06 * (k - 1))  # small dodge
            y = s.rate.clip(lower=7e-4).to_numpy()
            err = np.vstack([y - s.rate_lo.clip(lower=7e-4), s.rate_hi - y])
            ax.errorbar(x, y, yerr=np.clip(err, 0, None), color=c, marker=mk, ms=5, lw=1.5, capsize=0,
                        elinewidth=1, label=meth, zorder=3, markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.grid(True, color=GRID, lw=0.6, which="major")
        if i == 0:
            ax.set_title(varl, fontsize=9, color=TXT)
        if j == 0:
            ax.set_ylabel(f"{dsl}\nrealized exceedance rate")
        if i == 1:
            ax.set_xlabel("nominal rate 1 − α")
axes[0, 0].legend(frameon=False, loc="upper left")
fig.suptitle("VaR backtest, RiskAware(TCN): exceedance rate of z = ε/σ above the predicted quantile "
             "(test set, 95% block-bootstrap CI)", fontsize=9.5, color=TXT)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / "reliability_tcn.png", dpi=200)
plt.close(fig)

# ---- Figure 2: predicted K_ES vs required ----
a = 0.99
order = [(ds, m) for ds, _ in DS for m in ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]]
labels = [f"{'Az' if ds == 'azure' else 'Hw'} · {m.replace('_', ' ')}" for ds, m in order]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
for ax, (var, varl) in zip(axes, VARIANTS[1:]):
    for yi, (ds, m) in enumerate(order):
        r = R[(R.dataset == ds) & (R.model == m) & (R.variant == var) & np.isclose(R.alpha, a)].iloc[0]
        ax.plot([r.e_test_lo, r.e_test_hi], [yi, yi], color="#c8c8c8", lw=6, solid_capstyle="round", zorder=1)
        ax.plot([r.e_test], [yi], marker="|", color="#555555", ms=12, mew=2, zorder=2)
        for k, (meth, (c, mk)) in enumerate(STYLE.items()):
            s = L[(L.dataset == ds) & (L.model == m) & (L.variant == var) & (L.method == meth) & np.isclose(L.alpha, a)]
            ax.plot(s.K_ES, [yi + 0.22 * (k - 1)], marker=mk, color=c, ms=6, ls="none", zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8, label=meth if yi == 0 else None)
    ax.axhline(4.5, color="#bbbbbb", lw=0.8)
    ax.set_title(varl, fontsize=9, color=TXT)
    ax.set_xlabel("ES multiplier at α = 0.99 (in σ units)")
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_xlim(1.5, 15)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(labels); axes[0].invert_yaxis()
h, lab = axes[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], color="#c8c8c8", lw=6)); lab.append("required (test ES of z, 95% CI)")
fig.legend(h, lab, loc="lower center", ncol=4, frameon=False)
fig.suptitle("Predicted buffer multiplier K_ES vs the multiplier the test set required", fontsize=9.5, color=TXT)
fig.tight_layout(rect=[0, 0.07, 1, 0.95])
fig.savefig(OUT / "multiplier_vs_required.png", dpi=200)
plt.close(fig)
print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
