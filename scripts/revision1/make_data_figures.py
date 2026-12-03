"""Revision 1, Phase 0: dataset figures and corrected cold-start-reduction figure.

Reads only stored processed data and stored Phase 1/2 comparison CSVs.
Writes to graphs/revision1/phase0/. Does not touch any frozen result.

Run from the repo root:  py -3.11 scripts/revision1/make_data_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed"
RES = ROOT / "results"
OUT = ROOT / "graphs" / "revision1" / "phase0"
OUT.mkdir(parents=True, exist_ok=True)

YLABEL = "Invocations per minute"
SPLIT_COLORS = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_splits(folder: Path) -> dict:
    return {k: pd.read_csv(folder / f"{k}.csv", parse_dates=["timestamp"]) for k in ("train", "val", "test")}


def series_with_splits(ax, splits: dict, title: str) -> None:
    for name, df in splits.items():
        ax.plot(df["timestamp"], df["concurrency"], lw=0.4, color=SPLIT_COLORS[name],
                label=f"{name} ({len(df):,} min)")
    p99 = splits["train"]["concurrency"].quantile(0.99)
    ax.axhline(p99, color="black", ls="--", lw=0.8, label=f"train $P_{{99}}$ = {p99:,.0f}")
    ax.set_title(title)
    ax.set_ylabel(YLABEL)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.legend(loc="upper left", fontsize=8, ncol=4, frameon=False)


# Figure A: Azure demand series with chronological splits
az = load_splits(DATA / "azure")
fig, ax = plt.subplots(figsize=(11, 3.4))
series_with_splits(ax, az, "Azure Functions 2019: aggregated invocations per minute (after 1,440-min burn-in)")
fig.tight_layout()
fig.savefig(OUT / "azure_series_splits.png", dpi=200)
plt.close(fig)

# Figure B: Azure training demand distribution with the thresholds used in the paper
tr = az["train"]["concurrency"]
te = az["test"]["concurrency"]
fig, ax = plt.subplots(figsize=(7, 3.6))
bins = np.linspace(min(tr.min(), te.min()), max(tr.max(), te.max()), 90)
ax.hist(tr, bins=bins, alpha=0.75, color=SPLIT_COLORS["train"], label="train")
ax.hist(te, bins=bins, alpha=0.6, color=SPLIT_COLORS["test"], label="test")
for q, ls in ((0.90, ":"), (0.99, "--")):
    v = tr.quantile(q)
    ax.axvline(v, color="black", ls=ls, lw=0.9, label=f"train $P_{{{int(q*100)}}}$ = {v:,.0f}")
ax.set_yscale("log")
ax.set_xlabel(YLABEL)
ax.set_ylabel("Minutes (log scale)")
ax.set_title(f"Azure demand distribution (train skewness = {tr.skew():.2f})")
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "azure_demand_distribution.png", dpi=200)
plt.close(fig)

# Figure C: Huawei regions as small multiples (shared x, independent y)
regions = ["R1", "R2", "R3", "R4", "R5", "combined"]
fig, axes = plt.subplots(len(regions), 1, figsize=(11, 10), sharex=True)
for ax, r in zip(axes, regions):
    sp = load_splits(DATA / "huawei" / r)
    for name, df in sp.items():
        ax.plot(df["timestamp"], df["concurrency"], lw=0.35, color=SPLIT_COLORS[name])
    trr = sp["train"]["concurrency"]
    ter = sp["test"]["concurrency"]
    p99 = trr.quantile(0.99)
    ax.axhline(p99, color="black", ls="--", lw=0.7)
    label = "Combined" if r == "combined" else r
    ax.set_title(f"{label}: mean {pd.concat(sp.values())['concurrency'].mean():,.0f}/min, "
                 f"test max = {ter.max() / p99:.2f}x train $P_{{99}}$", fontsize=9, loc="left")
    ax.set_ylabel("Inv./min", fontsize=8)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
handles = [plt.Line2D([], [], color=c, lw=1.5) for c in SPLIT_COLORS.values()]
handles.append(plt.Line2D([], [], color="black", ls="--", lw=0.8))
fig.legend(handles, ["train", "val", "test", "train $P_{99}$"], loc="upper right", ncol=4, frameon=False, fontsize=8)
fig.suptitle("Huawei Cloud 2025: per-region and combined invocations per minute", x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(OUT / "huawei_regions.png", dpi=200)
plt.close(fig)

# Figure D: corrected cold-start reduction (Phase 1 vs Phase 2), all five wrappable models
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
LABELS = ["Reactive", "Forecast\nOnly", "Seasonal\nNaive", "Linear\nSeasonal", "TCN"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, (ds, p1, p2) in zip(axes, [
    ("Azure", RES / "phase1/azure/comparison.csv", RES / "phase2/azure/comparison.csv"),
    ("Huawei Combined", RES / "phase1/huawei/combined/comparison.csv", RES / "phase2/huawei/combined/comparison.csv"),
]):
    a = pd.read_csv(p1).set_index("model")["total_cold_starts"]
    b = pd.read_csv(p2).set_index("model")["total_cold_starts"]
    before = np.array([a[m] for m in MODELS], float)
    after = np.array([b[f"RiskAware({m})"] for m in MODELS], float)
    x = np.arange(len(MODELS))
    ax.bar(x - 0.2, before, 0.4, color="#A6A6A6", label="Phase 1 (unbuffered)")
    ax.bar(x + 0.2, after, 0.4, color="#2F6DB5", label="Phase 2 (RiskAware)")
    for xi, b0, b1 in zip(x, before, after):
        ax.text(xi + 0.2, b1 * 1.25, f"{(b1 / b0 - 1) * 100:.1f}%", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x, LABELS, fontsize=8)
    ax.set_title(f"{ds}: reduction {min(1 - after / before) * 100:.1f}-{max(1 - after / before) * 100:.1f}%", fontsize=10)
    ax.set_ylabel("Total cold starts (log scale)")
axes[0].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "cold_start_reduction.png", dpi=200)
plt.close(fig)

print("wrote", sorted(p.name for p in OUT.glob("*.png")))
