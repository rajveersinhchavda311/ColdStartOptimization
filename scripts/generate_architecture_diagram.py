"""
High-level architecture diagram for the paper (Fig. 1).
Pure matplotlib — manually placed boxes with computed, non-overlapping coordinates.
Outputs: graphs/architecture/system_architecture.png (300 dpi) and .pdf (vector).
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJECT_ROOT, "graphs", "architecture")
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Palette (soft, print-safe, grayscale-distinguishable by border)
# ----------------------------------------------------------------------
COL = {
    "data": ("#eef3fb", "#33527a"),   # blue
    "s1":   ("#eaf5ec", "#2f6b3a"),   # green
    "s2":   ("#fdf1e6", "#9c5a1c"),   # orange
    "s3":   ("#fbecec", "#8c2d2d"),   # red
    "ev":   ("#f0eef7", "#4b3b73"),   # purple
}
BAND_FC = "#f7f9fc"
TXT = "#141414"

SOLID = "#2b2b2b"            # training / offline + frozen params
DASH = "#9c5a1c"            # test / online data
DASHSTYLE = (0, (5, 3))

fig, ax = plt.subplots(figsize=(16.0, 10.6), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(-6, 100)
ax.axis("off")


def box(x, y, w, h, title, lines, kind, title_size=12.0, body_size=9.6):
    fill, edge = COL[kind]
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.30,rounding_size=0.9",
        linewidth=1.6, edgecolor=edge, facecolor=fill, zorder=3))
    if title:
        ax.text(x, y + h / 2 - 2.3, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=edge, zorder=4)
        ax.text(x, y - 1.4, "\n".join(lines), ha="center", va="center",
                fontsize=body_size, color=TXT, zorder=4, linespacing=1.5)
    else:
        ax.text(x, y, "\n".join(lines), ha="center", va="center",
                fontsize=body_size, color=TXT, zorder=4, linespacing=1.5)


def band(x, y, w, h, label, edge):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.2,rounding_size=1.2",
        linewidth=1.3, edgecolor=edge, facecolor=BAND_FC,
        linestyle=(0, (6, 4)), zorder=1))
    ax.text(x - w / 2 + 1.6, y + h / 2 - 1.9, label, ha="left", va="center",
            fontsize=11.0, fontweight="bold", color=edge, zorder=2)


def arrow(p, q, color=SOLID, style="-", label=None, lw=1.7,
          lpos=0.5, ldx=0.0, ldy=1.3, rad=0.0, lsize=8.6):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle="-|>", mutation_scale=15,
        linewidth=lw, color=color, linestyle=style,
        connectionstyle=f"arc3,rad={rad}", zorder=2, shrinkA=2, shrinkB=2))
    if label:
        mx = p[0] + (q[0] - p[0]) * lpos + ldx
        my = p[1] + (q[1] - p[1]) * lpos + ldy
        ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                color=color, zorder=5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.92))


# ======================================================================
# STAGE 0 — Data pipeline  (band 84-98)
# ======================================================================
band(50, 91, 96, 14, "STAGE 0   DATA PIPELINE", COL["data"][1])
y0, bw, bh = 90.5, 20.5, 8.6
xs = [14, 37, 61, 85]
box(xs[0], y0, bw, bh, "Raw traces",
    ["Azure 2019, Huawei 2025", "(per-function invocations)"], "data")
box(xs[1], y0, bw, bh, "Aggregate",
    ["per-minute demand", "d(t) = invocations / min"], "data")
box(xs[2], y0, bw, bh, "Lag features",
    ["lag_1 ... lag_10 + lag_1440", "burn-in: drop first 1440"], "data")
box(xs[3], y0, bw, bh, "Split 60/20/20",
    ["chronological", "train | val | test"], "data")
for a, b in zip(xs[:-1], xs[1:]):
    arrow((a + bw / 2, y0), (b - bw / 2, y0))

# ======================================================================
# STAGE 1 — Base forecaster  (band 69.5-81.5)
# ======================================================================
band(50, 75.5, 96, 12, "STAGE 1   BASE FORECASTER  (model-agnostic)", COL["s1"][1])
y1 = 73.8
box(50, y1, 62, 7.0, "Fit base forecaster on train   (val: early stopping)",
    ["Reactive    Forecast-Only    Seasonal-Naive    Linear-Seasonal    TCN",
     "Static-P90 evaluated as a constant baseline (not wrapped)"],
    "s1", title_size=11.5, body_size=9.2)
arrow((85, y0 - bh / 2), (63, y1 + 3.5), SOLID,
      label="train (fit)", rad=-0.12, lpos=0.5, ldx=5.0, ldy=0.4)
arrow((85, y0 - bh / 2), (50, y1 + 3.5), DASH, style=DASHSTYLE,
      label="test: lag features", rad=0.18, lpos=0.62, ldx=11, ldy=-0.2)

# ======================================================================
# STAGE 2 (left, offline) | STAGE 3 (right, online)   (band 15-67)
# ======================================================================
band(26, 41, 46, 52, "STAGE 2   EVT-CVaR CALIBRATION   (offline, train only)", COL["s2"][1])
band(74, 41, 46, 52, "STAGE 3   RISK-AWARE INFERENCE   (online, test, sequential)", COL["s3"][1])

cy = [58, 49, 40, 31, 22]      # shared row centers
bx, bxh = 38, 6.8

# Stage 2
box(26, cy[0], bx, bxh, "", ["Training residuals", "eps = d_train - d_base"], "s2")
box(26, cy[1], bx, bxh, "", ["sigma_train = std(eps)", "standardize  z = eps / sigma_train"], "s2")
box(26, cy[2], bx, bxh, "", ["Peaks-Over-Threshold", "u = P90(z)"], "s2")
box(26, cy[3], bx, bxh, "", ["Fit GPD  (MLE)", "shape xi ,  scale beta"], "s2")
box(26, cy[4], bx, bxh, "", ["CVaR_z   at   alpha = 0.99"], "s2", body_size=10.4)
for a, b in zip(cy[:-1], cy[1:]):
    arrow((26, a - bxh / 2), (26, b + bxh / 2))

# Stage 3
box(74, cy[0], bx, bxh, "", ["Reconstruct residual  (leakage-free)",
                             "eps(t-1) = lag_1(t) - d_base(t-1)"], "s3", body_size=9.2)
box(74, cy[1], bx, bxh, "", ["Rolling volatility   sigma_t = std(last W=30)",
                             "warm-up: sigma_train"], "s3", body_size=9.2)
box(74, cy[2], bx, bxh, "", ["Buffer", "b(t) = sigma_t  x  CVaR_z"], "s3", body_size=10.0)
box(74, cy[3], bx, bxh, "", ["Risk-aware prediction", "d_risk(t) = d_base(t) + b(t)"], "s3")
box(74, cy[4], bx, bxh, "", ["Provisioned", "p(t) = ceil( d_risk(t) )"], "s3")
for a, b in zip(cy[:-1], cy[1:]):
    arrow((74, a - bxh / 2), (74, b + bxh / 2))

# Base forecaster -> Stage 2 (train) and Stage 3 (test)
arrow((42, y1 - 3.5), (26, cy[0] + bxh / 2), SOLID,
      label="train: d_base", lpos=0.5, ldx=-3.5, ldy=0.7)
arrow((58, y1 - 3.5), (74, cy[0] + bxh / 2), DASH, style=DASHSTYLE,
      label="test: d_base", lpos=0.5, ldx=3.5, ldy=0.7)

# Frozen-parameter handoffs S2 -> S3
arrow((26 + bx / 2, cy[1]), (74 - bx / 2, cy[1]), SOLID,
      label="sigma_train (warm-up)", lpos=0.5, ldy=1.6, lsize=8.4)
arrow((26 + bx / 2, cy[4]), (74 - bx / 2, cy[2]), SOLID,
      label="CVaR_z (frozen)", rad=-0.10, lpos=0.5, ldy=-1.7, lsize=8.4)

# ======================================================================
# STAGE 4 — Simulator + evaluation  (band 1-13)
# ======================================================================
band(50, 7.0, 96, 12, "PROVISIONING SIMULATOR  &  EVALUATION", COL["ev"][1])
y4 = 5.8
box(27, y4, 38, 8.0, "Simulator",
    ["Cold = max(0, d-p)    Idle = max(0, p-d)", "Cost = 10 x Cold + 1 x Idle"],
    "ev", body_size=9.4)
box(73, y4, 44, 8.0, "Evaluation metrics",
    ["Request SLA     Extreme SLA  (d > P99 train)", "Total cost     Cold-start rate"],
    "ev", body_size=9.4)
arrow((27 + 19, y4), (73 - 22, y4))

arrow((74, cy[4] - bxh / 2), (27, y4 + 4.0), SOLID,
      label="provisioned p(t)", rad=0.12, lpos=0.5, ldx=7.0, ldy=0.4)
arrow((72, y0 - bh / 2), (29, y4 + 4.0), DASH, style=DASHSTYLE,
      label="test: actual demand d(t)", rad=0.30, lpos=0.9, ldx=-2.0, ldy=2.2, lsize=8.4)

# ======================================================================
# Legend strip (dedicated area below everything, no overlap)
# ======================================================================
ly = -3.5
ax.add_patch(FancyArrowPatch((20, ly), (26, ly), arrowstyle="-|>",
             mutation_scale=13, color=SOLID, lw=2.0))
ax.text(27, ly, "training / offline data + frozen parameters",
        ha="left", va="center", fontsize=9.4, color=TXT)
ax.add_patch(FancyArrowPatch((58, ly), (64, ly), arrowstyle="-|>",
             mutation_scale=13, color=DASH, lw=2.0, linestyle=DASHSTYLE))
ax.text(65, ly, "test / online data flow",
        ha="left", va="center", fontsize=9.4, color=TXT)

ax.set_title("Dynamic Risk-Aware Provisioning Framework — System Architecture",
             fontsize=15.5, fontweight="bold", color="#1a1a1a", pad=12)

plt.tight_layout()
png = os.path.join(OUT_DIR, "system_architecture.png")
pdf = os.path.join(OUT_DIR, "system_architecture.pdf")
fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(pdf, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {png}")
print(f"Saved: {pdf}")
