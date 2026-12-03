"""Revision 1 / Phase 7: regenerate the manuscript figures invalidated by the calibration fix (A2-ii).

  dynamic_buffer.png          RiskAware(TCN) on the Azure test set: demand / base / provisioned, rolling sigma_t,
                              and the buffer b_t = sigma_t * CVaR_z for the fixed fit vs the original fit
  cold_start_reduction.png    total cold starts before / after wrapping (fixed method), all 5 models, both datasets
All from cached, gate-verified base predictions (no retraining).
Outputs: graphs/revision1/phase7/
Run from repo root:  py -3.11 scripts/revision1/phase7_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import MODELS, load_series, fit_consistent, evt_K  # noqa: E402

OUT = ROOT / "graphs/revision1/phase7"
OUT.mkdir(parents=True, exist_ok=True)
H = pd.read_csv(ROOT / "results/revision1/phase2_frontier/headline.csv")
TXT, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": TXT, "xtick.color": TXT,
                     "ytick.color": TXT, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN = "#257de0", "#f47230", "#8a8a8a", "#00b894"

# ---- dynamic buffer (Azure, TCN)
s = load_series("azure", "TCN")
p, _ = fit_consistent(s["eps_tr"])
K_fix = evt_K(p, 0.99)[1]
K_v12 = float(s["evt_static"]["cvar_z"])
h = H[(H.dataset == "azure") & (H.model == "TCN")].set_index("config")
assert np.isclose(K_fix, h.loc["RiskAwareC", "K"]) and np.isclose(K_v12, h.loc["RiskAware_v12", "K"])
sig = s["sig_dyn"]
b_fix, b_v12 = sig * K_fix, sig * K_v12
prov = np.maximum(np.ceil(s["pred"] + b_fix), 0)
t = np.arange(len(sig)) / 60.0
fig, ax = plt.subplots(3, 1, figsize=(10, 7.2), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1, 1]))
ax[0].plot(t, s["actual"] / 1e3, color="#222222", lw=0.6, label="demand $d_t$")
ax[0].plot(t, s["pred"] / 1e3, color=GREY, lw=0.6, label="TCN forecast $\\hat d_t$")
ax[0].plot(t, prov / 1e3, color=BLUE, lw=0.6, label="provisioned $\\lceil \\hat d_t + b_t\\rceil$ (fixed fit)")
e = s["ext99"]
ax[0].scatter(t[e], s["actual"][e] / 1e3, s=10, color=ORANGE, zorder=3, label=f"extreme minutes (|E| = {e.sum()})")
ax[0].set_ylabel("invocations/min (thousands)")
ax[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
ax[1].plot(t, sig / 1e3, color=GREEN, lw=0.7)
ax[1].axhline(s["sigma_train"] / 1e3, color=GREY, ls="--", lw=0.8)
ax[1].text(t[-1], s["sigma_train"] / 1e3, "  $\\sigma_{\\mathrm{train}}$", va="center", ha="left", color=TXT, fontsize=8)
ax[1].set_ylabel("$\\sigma_t$ (thousands)")
ax[2].plot(t, b_fix / 1e3, color=BLUE, lw=0.7, label=f"fixed fit, CVaR$_z$ = {K_fix:.2f}")
ax[2].plot(t, b_v12 / 1e3, color=ORANGE, lw=0.7, label=f"original fit, CVaR$_z$ = {K_v12:.2f}")
ax[2].set_ylabel("buffer $b_t$ (thousands)")
ax[2].set_xlabel("test time (hours)")
ax[2].legend(loc="upper left", frameon=False, fontsize=8)
for a in ax:
    a.grid(True, color=GRID, lw=0.6)
    a.margins(x=0.01)
fig.suptitle("RiskAware(TCN) on the Azure test set: the buffer $b_t = \\sigma_t \\cdot \\mathrm{CVaR}_z$ tracks local volatility",
             fontsize=10, color=TXT)
fig.tight_layout(rect=[0, 0, 0.97, 0.96])
fig.savefig(OUT / "dynamic_buffer.png", dpi=200)
plt.close(fig)

# ---- cold-start reduction (fixed method)
LAB = ["Reactive", "Forecast\nOnly", "Seasonal\nNaive", "Linear\nSeasonal", "TCN"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for a, (ds, name) in zip(axes, [("azure", "Azure"), ("huawei_combined", "Huawei Combined")]):
    g = H[H.dataset == ds].set_index(["model", "config"]).cold_units
    before = np.array([g[(mo, "base")] for mo in MODELS])
    after = np.array([g[(mo, "RiskAwareC")] for mo in MODELS])
    x = np.arange(len(MODELS))
    a.bar(x - 0.2, before, 0.38, color=GREY, label="unbuffered base model")
    a.bar(x + 0.2, after, 0.38, color=BLUE, label="RiskAware, fixed calibration ($\\alpha$ = 0.99)")
    for xi, b0, b1 in zip(x, before, after):
        a.text(xi + 0.2, b1 * 1.3, f"{(b1 / b0 - 1) * 100:.1f}%", ha="center", fontsize=7.5, color=TXT)
    a.set_yscale("log")
    a.set_xticks(x, LAB, fontsize=8)
    red = 1 - after / before
    a.set_title(f"{name}: cold-start reduction {red.min() * 100:.1f}–{red.max() * 100:.1f}%", fontsize=9.5, color=TXT)
    a.set_ylabel("total cold starts (log scale)")
    a.grid(True, axis="y", color=GRID, lw=0.6)
    a.yaxis.set_major_locator(mt.LogLocator(base=10))
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout(rect=[0, 0.08, 1, 1])
fig.savefig(OUT / "cold_start_reduction.png", dpi=200)
plt.close(fig)
print("wrote", sorted(q.name for q in OUT.glob("*.png")))
