"""Revision 1 / Phase 7: regression check of the manuscript's load-bearing numbers.

Recomputes every number quoted in the prose of paper/Part1_reviewed.tex from the frozen revision1 result CSVs,
formats it at the printed precision and asserts the string occurs in the manuscript. Also checks that every
generated table (results/revision1/phase7_paper/tables/*.tex) is included verbatim, and sweeps for stale strings
from the originally submitted calibration and from the pre-revision phase structure.
Run from repo root after ANY manuscript edit:  py -3.11 scripts/revision1/verify_paper_numbers.py
Exit 0 = all checks pass.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/revision1"
TEX = (ROOT / "paper/Part1_reviewed.tex").read_text(encoding="utf-8")
FAIL, N = [], [0]


def chk(needle, label=""):
    N[0] += 1
    if needle not in TEX:
        FAIL.append(f"missing {needle!r}  [{label}]")


def absent(needle, label=""):
    N[0] += 1
    if needle in TEX:
        FAIL.append(f"stale {needle!r} present  [{label}]")


def ok(cond, label):
    N[0] += 1
    if not cond:
        FAIL.append(f"assert failed  [{label}]")


def c(x):  # thousands separator as typeset in prose
    return f"{int(round(x)):,}"


def M(x, d=1):
    return f"{x / 1e6:.{d}f}M"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def rng(lo, hi, d=1, scale=100):
    return f"{scale * lo:.{d}f}--{scale * hi:.{d}f}"


# ------------------------------------------------------------------ generated tables are included verbatim
# (wide tables are wrapped in \resizebox{\linewidth}{!}{% ... %} in the manuscript; layout only, so strip it here)
TEX_TABLES = TEX.replace("\\resizebox{\\linewidth}{!}{%\n", "").replace("\\end{tabular}%\n}", "\\end{tabular}")
for t in sorted((R / "phase7_paper/tables").glob("*.tex")):
    body = t.read_text(encoding="utf-8").rstrip("\n")
    N[0] += 1
    if body not in TEX_TABLES:
        FAIL.append(f"table {t.name} not included verbatim")

# ------------------------------------------------------------------ headline (Azure + Huawei, fixed fit)
H = pd.read_csv(R / "phase2_frontier/headline.csv").set_index(["dataset", "model", "config"])
az, hw = "azure", "huawei_combined"
MODELS = ["Reactive", "Forecast_Only", "Seasonal_Naive", "Linear_Seasonal", "TCN"]
t = H.loc[(az, "TCN", "RiskAwareC")]
b = H.loc[(az, "TCN", "base")]
chk(f"{t.request_sla:.5f}", "Azure TCN request SLA")
chk(f"extreme SLA {t.extreme_sla:.4f}", "Azure TCN extreme SLA")
chk(c(t.cold_units), "Azure TCN cold")
chk(c(b.cold_units), "Azure TCN base cold")
chk(f"{pct(1 - t.cold_units / b.cold_units)}\\%", "Azure TCN reduction")
chk(f"{t.cold_start_rate:.4f}", "Azure TCN CS rate")
chk(M(t.total_cost), "Azure TCN cost")
chk(M(b.total_cost), "Azure TCN base cost")
red = {ds: [1 - H.loc[(ds, m, "RiskAwareC")].cold_units / H.loc[(ds, m, "base")].cold_units for m in MODELS] for ds in (az, hw)}
chk(rng(min(red[az]), max(red[az])) + "\\%", "Azure reduction range")
chk(rng(min(red[hw]), max(red[hw])) + "\\%", "Huawei reduction range")
w = [H.loc[(az, m, "RiskAwareC")] for m in MODELS]
ok(min(x.request_sla for x in w) >= 0.99958, "Azure min request SLA >= 0.99958")
chk("at least 0.99958", "Azure min request SLA text")
ok(min(x.extreme_sla for x in w) >= 0.9959, "Azure min extreme SLA >= 0.9959")
chk("extreme SLA at least 0.9959", "Azure min extreme SLA text")
for m, s in [("TCN", "+"), ("Linear_Seasonal", "-"), ("Seasonal_Naive", "-")]:
    d = H.loc[(az, m, "RiskAwareC")].total_cost / H.loc[(az, m, "base")].total_cost - 1
    chk(f"{pct(abs(d))}\\%", f"Azure 10:1 cost change {m}")
for m in ("Linear_Seasonal", "Seasonal_Naive"):
    chk(M(H.loc[(az, m, "base")].cold_units), f"Azure base cold {m}")
chk(M(H.loc[(az, "TCN", "RiskAware_v12")].total_cost), "Azure v12 TCN cost")
th, hb = H.loc[(hw, "TCN", "RiskAwareC")], H.loc[(hw, "TCN", "base")]
chk(f"{hb.extreme_sla:.3f} to {th.extreme_sla:.3f}", "Huawei TCN extreme SLA abstract")
chk(f"{pct(1 - th.cold_units / hb.cold_units)}\\% on the combined Huawei", "Huawei TCN reduction")
hwr = [H.loc[(hw, m, "RiskAwareC")] for m in MODELS]
chk(f"{min(x.request_sla for x in hwr):.4f}--{max(x.request_sla for x in hwr):.4f}", "Huawei request range")
chk(f"{min(x.extreme_sla for x in hwr):.3f}--{max(x.extreme_sla for x in hwr):.3f}", "Huawei extreme range")
chk(f"{hb.total_cost / 1e6:.2f}M$\\rightarrow${th.total_cost / 1e6:.2f}M", "Huawei TCN cost change")
rx = H.loc[(hw, "Reactive", "RiskAwareC")]
chk(f"{rx.total_cost / 1e6:.2f}M), {rx.total_cost / th.total_cost * 100 - 100:.0f}\\% more", "Huawei Reactive cost")
chk(f"{rx.request_sla:.4f} request, {rx.extreme_sla:.4f} extreme", "Huawei Reactive SLAs")

# ------------------------------------------------------------------ EVT parameters, buffers
G = norm.pdf(norm.ppf(0.99)) / 0.01
chk(f"{G:.4f}", "K Gaussian")
E = pd.read_csv(R / "phase4_regions/region_evt.csv").set_index(["dataset", "model"])
ratios = E.cvar_fixed / G
ra = ratios.loc[az]
chk(f"${ra.min():.2f}\\times$ to ${ra.max():.2f}\\times$", "Azure EVT/Gaussian ratio range")
ok(len(ratios) == 35, "35 model-series pairs in region_evt")
# 14 pairs = 7 series x {Reactive, TCN}
p14 = E[E.index.get_level_values("model").isin(["Reactive", "TCN"])]
r14 = p14.cvar_fixed / G
chk(f"by ${r14.min():.2f}\\times$ (Reactive, R5) to ${r14.max():.2f}\\times$ (Reactive, R2), median ${r14.median():.2f}\\times$", "14-pair ratios")
chk(f"positive in {(p14.xi_fixed > 0).sum()} of the 14 pairs", "14-pair xi>0")
tx = p14.xs("TCN", level="model").xi_fixed
ok((tx > 0).all(), "all TCN xi > 0")
chk(f"$\\xi={tx.min():.3f}$--${tx.max():.3f}$", "TCN xi range")
nrev = sum(E.loc[(d, "TCN")].xi_fixed > E.loc[(d, "Reactive")].xi_fixed for d in tx.index)
chk(["zero", "one", "two", "three", "four", "five", "six", "seven"][nrev] + " of the seven series", "TCN heavier than Reactive")
sn = E.loc[(az, "Seasonal_Naive")]
chk(f"$\\xi={sn.xi_fixed:.4f}$", "SN xi")
chk(f"({sn.cvar_fixed:.4f})", "SN CVaR")
chk(f"$\\xi={E.loc[(az, 'TCN')].xi_fixed:.3f}$", "Azure TCN xi")
chk(f"0.022", "v12 xi")
ok(abs(E.loc[(az, "TCN")].xi_v12 - 0.022) < 5e-4, "v12 TCN xi 0.022")
B = pd.read_csv(R / "phase7_paper/buffer_extreme.csv").set_index(["dataset", "model"])
bt, bs = B.loc[(az, "TCN")], B.loc[(az, "Seasonal_Naive")]
chk(f"{c(bt.buffer_extreme)} vs.\\ {c(bt.buffer_normal)}", "TCN buffer extreme/normal")
chk(f"{c(bs.buffer_extreme)} vs.\\ {c(bs.buffer_normal)}", "SN buffer extreme/normal")
smaller = sorted(m for m in MODELS if B.loc[(az, m)].buffer_extreme < B.loc[(az, m)].buffer_normal)
ok(smaller == ["Forecast_Only", "Seasonal_Naive"], "smaller extreme buffer: FO, SN only")
chk(f"$\\sigma_{{\\mathrm{{train}}}}={bt.sigma_train:,.0f}$".replace(",", "{,}"), "TCN sigma_train")
chk(f"({c(bt.buffer_mean)} and {c(B.loc[(az, 'Linear_Seasonal')].buffer_mean)} units/min)", "TCN/LS mean buffer")
chk(f"({c(B.loc[(az, 'Forecast_Only')].buffer_mean)})", "FO mean buffer")

# ------------------------------------------------------------------ calibration backtest
C = pd.read_csv(R / "phase1_calibration/calibration_long.csv")
C["a"] = C.alpha.round(4)
C8 = C[C.model != "Seasonal_Naive"]
fx = C8[C8.variant == "dynamic_consist"]
ok(fx.groupby(["dataset", "model"]).ngroups == 8, "8 calibration series")
gmed = fx[fx.method == "Gaussian"].groupby("a").rate_ratio.median()
for a in (0.95, 0.99, 0.999):
    chk(f"{gmed[a]:.2f}", f"Gaussian median ratio {a}")
emed = fx[fx.method == "EVT"].groupby("a").rate_ratio.median()
chk(f"{emed[[0.95, 0.975, 0.99, 0.995]].min():.2f}--{emed[[0.95, 0.975, 0.99, 0.995]].max():.2f}", "EVT median ratio range")
chk(f"{gmed[0.99]:.1f}", "Gaussian 3.7x")
gm = fx[(fx.method == "Gaussian") & (fx.a >= 0.975)]
ok(((gm.p_kupiec < 0.05) & (gm.p_mf_under < 0.05)).all(), "Gaussian rejected (Kupiec+ES) 8/8 at alpha>=0.975")
e99 = fx[(fx.method == "EVT") & (fx.a == 0.99)].set_index(["dataset", "model"])
for ds, lab in [(az, "Azure"), (hw, "Huawei")]:
    r = e99.loc[(ds, "TCN")]
    chk(f"{pct(r.rate, 2)}\\% [{pct(r.rate_lo, 2)}, {pct(r.rate_hi, 2)}]", f"{lab} TCN EVT rate CI")
rej = e99[e99.p_kupiec < 0.05]
ok(sorted(rej.index) == sorted([(az, "Reactive"), (az, "Linear_Seasonal"), (az, "TCN"), (hw, "Forecast_Only")]), "EVT Kupiec rejections set")
ok((rej.rate > 0.01).all(), "EVT rejections are under-coverage")
chk(f"({pct(rej.rate.min(), 2)}--{pct(rej.rate.max(), 2)}\\%)", "EVT rejected rate range")
ea = e99.loc[az].es_ratio
chk(f"(ES ratio {ea.min():.2f}--{ea.max():.2f})", "Azure ES ratio range")
eh = e99.loc[(hw, "TCN")]
chk(f"(TCN ES ratio {eh.es_ratio:.2f}, McNeil--Frey $p<0.01$)", "Huawei TCN ES")
ok(eh.p_mf_under < 0.01, "Huawei TCN MF p < 0.01")
ok((e99.p_mf_under < 0.05).sum() == 2, "EVT ES rejections = 2")
m99 = fx[(fx.method == "Empirical") & (fx.a == 0.99)].set_index(["dataset", "model"])
ok((m99.p_kupiec >= 0.05).all(), "Empirical coverage accepted 8/8")
ok((m99.loc[hw].p_mf_under < 0.05).all() and len(m99.loc[hw]) == 4, "Empirical ES rejected all 4 Huawei")
g99 = fx[(fx.method == "Gaussian") & (fx.a == 0.99)].set_index(["dataset", "model"])
chk(f"by {pct(g99.loc[(az, 'TCN')].es_ratio - 1, 0)}\\% on Azure and {pct(g99.loc[(hw, 'TCN')].es_ratio - 1, 0)}\\% on Huawei", "Gaussian ES under-prediction")
v12 = C8[(C8.variant == "dynamic_deployed") & (C8.method == "EVT") & (C8.a == 0.99)].set_index(["dataset", "model"])
ok((v12.p_kupiec < 0.05).all() and len(v12) == 8, "v12 rejected 8/8")
chk(f"(median ratio {v12.rate_ratio.median():.2f})", "v12 median ratio")
chk(f"{pct(v12.loc[(az, 'TCN')].rate, 2)}\\%", "v12 Azure TCN rate")
snc = C[(C.model == "Seasonal_Naive") & (C.dataset == az) & (C.variant == "dynamic_consist") & (C.a == 0.99)].set_index("method")
chk(f"{pct(snc.loc['EVT'].rate)}\\% for EVT, {pct(snc.loc['Empirical'].rate)}\\% for the empirical quantile and {pct(snc.loc['Gaussian'].rate, 0)}\\% for the Gaussian", "SN fixed rates")

# ------------------------------------------------------------------ ablation, frontier, selection rule
A = pd.read_csv(R / "phase2_frontier/ablation.csv").set_index(["dataset", "model", "condition"])
C4 = "C4_dynamic_evt_consistent"
a0, a1 = A.loc[(az, "TCN", "C0_no_buffer")], A.loc[(az, "TCN", "C1_static_gaussian")]
h0, h1 = A.loc[(hw, "TCN", "C0_no_buffer")], A.loc[(hw, "TCN", "C1_static_gaussian")]
chk(f"{pct(1 - a1.cold_units / a0.cold_units)}\\% of the TCN's unbuffered cold starts on Azure ({a0.cold_units / 1e6:.1f}M$\\rightarrow${a1.cold_units / 1e6:.1f}M) and {pct(1 - h1.cold_units / h0.cold_units)}\\%", "C0->C1")
chk(f"from {a0.cold_start_rate:.4f} to {a1.cold_start_rate:.4f} and from {h0.cold_start_rate:.4f} to {h1.cold_start_rate:.4f}", "C0->C1 CS rate")
for ds, lab in [(az, "Azure"), (hw, "Huawei")]:
    c2, c4 = A.loc[(ds, "TCN", "C2_dynamic_gaussian")], A.loc[(ds, "TCN", C4)]
    chk(f"from {c2.extreme_sla:.4f} to {c4.extreme_sla:.4f}", f"{lab} C2->C4 extreme")
    chk(f"+{pct(c4.total_cost / c2.total_cost - 1)}\\%", f"{lab} C2->C4 cost")
GE = pd.read_csv(R / "phase2_frontier/gaussian_equivalent_alpha.csv").set_index(["dataset", "model", "config"])
for ds in (az, hw):
    v = GE.loc[(ds, "TCN", "RiskAwareC")].one_minus_gauss_alpha
    mant, ex = f"{v:.1e}".split("e")
    chk(f"$1-{mant}\\times10^{{{int(ex)}}}$", f"Gaussian-equivalent alpha {ds}")
Mt = pd.read_csv(R / "phase2_frontier/matched.csv")
mt = Mt[Mt.model == "TCN"]
# the targets shown in tab:sigma_matched
tgt = {az: ["min cost s.t. extreme_sla >= 0.995", "min cost s.t. request_sla >= 0.9999"],
       hw: ["min cost s.t. extreme_sla >= 0.93", "min cost s.t. request_sla >= 0.995"]}
mta = mt[(mt.dataset == az) & mt.kind.isin(tgt[az])].dynamic_vs_static
mth = mt[(mt.dataset == hw) & mt.kind.isin(tgt[hw])].dynamic_vs_static
ok((mt[mt.dataset == az].dynamic_vs_static.dropna() > 0).all(), "static cheaper at every Azure target")
ok((mt[mt.dataset == hw].dynamic_vs_static.dropna() < 0).all(), "dynamic cheaper at every Huawei target")
chk(f"costs {pct(mta.min(), 0)}--{pct(mta.max(), 0)}\\% more than a static", "Azure dynamic premium")
chk(f"the dynamic buffer is {pct(-mth.max(), 0)}--{pct(-mth.min(), 0)}\\% cheaper", "Huawei dynamic advantage")
chk(f"it is {pct(-mth.max(), 0)}--{pct(-mth.min(), 0)}\\% cheaper than a static scale", "Huawei dynamic advantage (discussion)")
S = pd.read_csv(R / "phase4_regions/selection_rule.csv")
sr = S.set_index(["target_metric", "indicator"])
chk(f"{pct(sr.loc[('request_sla', 'sigma_ratio')].share_dynamic_cheaper, 0)}\\% (request SLA) and {pct(sr.loc[('extreme_sla', 'sigma_ratio')].share_dynamic_cheaper, 0)}\\% (extreme SLA)", "share dynamic cheaper")
chk(f"$\\rho={sr.loc[('request_sla', 'sigma_ratio')].spearman:.2f}$ and ${sr.loc[('extreme_sla', 'sigma_ratio')].spearman:.2f}$".replace("=-", "=-").replace("$-", "$-"), "deployment spearman")
chk(f"$\\rho=+{sr.loc[('request_sla', 'val_sigma_ratio')].spearman:.2f}$ and $+{sr.loc[('extreme_sla', 'val_sigma_ratio')].spearman:.2f}$", "validation spearman")
vs = S[S.indicator == "val_sigma_ratio"]
vs2 = vs[vs.target_metric.isin(["request_sla", "extreme_sla"])]
acc2 = vs2[["accuracy_thr1", "accuracy_thr2", "accuracy_thr3"]].values
chk(f"in only {pct(acc2.min(), 0)}--{pct(acc2.max(), 0)}\\% of cases", "threshold rule accuracy")
rd = S.drop_duplicates("target_metric")
chk(f"{pct(rd.regret_always_dynamic.min(), 0)}--{pct(rd.regret_always_dynamic.max(), 0)}\\% more, whereas always using static volatility costs {pct(rd.regret_always_static.min(), 0)}--{pct(rd.regret_always_static.max(), 0)}\\%", "regrets")

# ------------------------------------------------------------------ sensitivity (alpha, W, theta)
FA = pd.read_csv(R / "phase2_frontier/frontier_alpha.csv")
fa = FA[(FA.model == "TCN") & (FA.sigma == "dynamic") & (FA.method == "EVT")]
for ds, d in [(az, 1), (hw, 3)]:
    x95 = fa[(fa.dataset == ds) & (fa.alpha.round(3) == 0.95)].iloc[0]
    x99 = fa[(fa.dataset == ds) & (fa.alpha.round(3) == 0.99)].iloc[0]
    chk(f"{pct(1 - x95.total_cost / x99.total_cost)}\\%", f"alpha 0.95 saving {ds}")
    chk(f"{x95.extreme_sla:.4f}", f"alpha 0.95 extreme SLA {ds}")
    if ds == az:
        chk(f"(487.1M$\\rightarrow${x95.total_cost / 1e6:.1f}M)", "alpha 0.95 Azure cost")
        ok(abs(x99.total_cost - t.total_cost) < 1, "frontier alpha 0.99 == headline")
WS = pd.read_csv(R / "phase5_shift/w_sensitivity.csv")
ws = WS[WS.model == "TCN"].set_index(["dataset", "W"])
w60 = ws.loc[(az, 60)]
chk(f"($W=60$: {M(w60.total_cost)}, $-{pct(1 - w60.total_cost / ws.loc[(az, 30)].total_cost)}\\%$, at extreme SLA {w60.extreme_sla:.4f})", "W=60 Azure")
w120 = ws.loc[(hw, 120)]
chk(f"$W=120$ costs {pct(w120.total_cost / ws.loc[(hw, 30)].total_cost - 1)}\\% more with lower extreme SLA ({w120.extreme_sla:.4f})", "W=120 Huawei")
ok(ws.loc[hw].total_cost.idxmin() == 30, "W=30 cheapest on Huawei")
chk(f"between {pct(ws.var_exc_rate.min(), 2)}\\% and {pct(ws.var_exc_rate.max(), 2)}\\%", "W VaR exceedance range")
TS = pd.read_csv(R / "phase7_paper/theta_sensitivity.csv")
tt = TS[(TS.dataset == az) & (TS.model == "TCN")].set_index("theta")
chk(f"{tt.xi[85]:.3f}, {tt.xi[90]:.3f} and {tt.xi[95]:.3f}", "theta xi")
chk(f"from {tt.K[85]:.2f} to {tt.K[95]:.2f}", "theta CVaR")
tsc = TS[TS.model == "TCN"].copy()
base90 = tsc[tsc.theta == 90].set_index("dataset").total_cost
dev = max(abs(r.total_cost / base90[r.dataset] - 1) for r in tsc.itertuples())
ok(dev <= 0.08, f"theta cost within 8% (max {dev:.3f})")
chk("1/11\\approx0.09", "newsvendor")

# ------------------------------------------------------------------ robustness: seeds, bootstrap, paired
SS = pd.read_csv(R / "phase3_stats/seed_summary.csv").set_index(["dataset", "condition", "metric"])
sa_, sh_ = SS.loc[(az, C4, "total_cost")], SS.loc[(hw, C4, "total_cost")]
chk(f"{M(sa_['mean'])} $\\pm$ {M(sa_['sd'])}", "Azure seed cost")
chk(f"{sh_['mean'] / 1e6:.3f}M $\\pm$ {sh_['sd'] / 1e6:.3f}M", "Huawei seed cost")
SR = pd.read_csv(R / "phase3_stats/seed_runs.csv")
s1 = SR.drop_duplicates(["dataset", "seed"])
ok(s1.groupby("dataset").seed.nunique().eq(10).all(), "10 seeds each")
ok((s1.xi_fixed > 0.23).all(), "xi > 0.23 in every seed")
ve = s1.groupby("dataset").var_exc_rate_fixed_099.mean()
chk(f"({pct(ve[az], 2)}\\% and {pct(ve[hw], 2)}\\%)", "seed VaR exceedance")
piv = SR.pivot_table(index=["dataset", "seed"], columns="condition", values=["request_sla", "extreme_sla", "total_cost"])
for oth in ("C0_no_buffer", "C2_dynamic_gaussian", "C3_static_evt", "C4_v12_dynamic_evt"):
    for met in ("request_sla", "extreme_sla", "total_cost"):
        ok((piv[(met, C4)] > piv[(met, oth)]).all(), f"C4 > {oth} on {met} in all seeds")
BC = pd.read_csv(R / "phase3_stats/bootstrap_ci.csv")
bsd = BC[(BC.dataset == hw) & (BC.model == "TCN") & (BC.condition == C4) & (BC.block == 60) & (BC.metric == "extreme_sla")].boot_sd.iloc[0]
ssd = SS.loc[(hw, C4, "extreme_sla")]["sd"]
chk(f"({bsd:.3f}) is about 30 times the seed standard deviation ({ssd:.4f})", "bootstrap vs seed sd")
ok(25 <= bsd / ssd <= 35, f"bootstrap/seed sd ratio about 30 ({bsd / ssd:.1f})")
PD = pd.read_csv(R / "phase3_stats/paired_differences.csv")
pdt = PD[(PD.model == "TCN") & (PD.block == 60)].set_index(["dataset", "comparison", "metric"])
x = pdt.loc[(hw, "C4 - C3_static_evt", "extreme_sla")]
chk(f"by {x['diff']:.3f} [{x.lo:.3f}, {x.hi:.3f}]", "Huawei C4-C3 extreme")
x = pdt.loc[(az, "C4 - C3_static_evt", "extreme_sla")]
chk(f"({x['diff']:.4f} [$-${abs(x.lo):.4f}, {x.hi:.4f}])", "Azure C4-C3 extreme")
ok(x.lo < 0 < x.hi, "Azure C4-C3 extreme CI covers 0")
y = pdt.loc[(az, "C4 - C3_static_evt", "total_cost")]
ok(y.lo > 0, "Azure C4-C3 cost significant")
chk(f"(+{M(y['diff'])})", "Azure C4-C3 cost")
for ds in (az, hw):
    for comp in ("C4 - C0_no_buffer", "C4 - C2_dynamic_gaussian", "C4 - C4_v12_dynamic_evt"):
        ok(pdt.loc[(ds, comp, "extreme_sla")].lo > 0, f"{comp} extreme significant {ds}")

# ------------------------------------------------------------------ comparators
SB = pd.read_csv(R / "phase4_baselines/static_baselines.csv").set_index(["dataset", "model"])
p999, p99 = SB.loc[(az, "Static_P99.9")], SB.loc[(az, "Static_P99")]
chk(f"{p999.total_cost / t.total_cost:.1f} times the cost ({p999.total_cost / 1e6:,.1f}M vs.\\ {M(t.total_cost)})", "Static P99.9")
chk(f"({M(p99.total_cost)}) and less reliable (extreme SLA {p99.extreme_sla:.4f})", "Static P99")
for ds, lab in [(az, "Azure"), (hw, "Huawei")]:
    rw = SB.loc[(ds, "RiskAwareC(Static_P90)")].total_cost / H.loc[(ds, "TCN", "RiskAwareC")].total_cost - 1
    chk(f"{pct(rw, 0)}\\% more than RiskAware(TCN) on {lab}" if ds == az else f"{pct(rw, 0)}\\% more on Huawei", f"RiskAware(Static P90) {lab}")
CM = pd.read_csv(R / "phase4_baselines/comparators.csv")
for ds, lab in [(az, "Azure"), (hw, "Huawei")]:
    e = CM[(CM.dataset == ds) & (CM.model == "TCN") & (CM.method == "EVT_C4") & (CM.level.round(4) == 0.99)].iloc[0]
    chk(f"{pct(e.cold_start_rate, 2)}\\% on {lab}", f"EVT CS rate {lab}")
q = CM[(CM.dataset == hw) & (CM.level.round(4) == 0.99)]
chk(f"$\\tau=0.99$: {pct(q[q.method == 'QTCN'].cold_start_rate.iloc[0], 2)}\\% cold-start rate against 1\\%; CQR {pct(q[q.method.str.startswith('CQR')].cold_start_rate.iloc[0], 2)}\\%", "QTCN/CQR CS rate")
MM = pd.read_csv(R / "phase4_baselines/matched.csv")
mmt = MM[MM.model == "TCN"]
cqr = "CQR(QTCN0.99)"
ma = mmt[mmt.dataset == az]
sav = 1 - ma[cqr] / ma.EVT_C4
chk(f"at {pct(sav.min(), 0)}--{pct(sav.max(), 0)}\\% lower cost", "Azure CQR cheaper")
mh = mmt[(mmt.dataset == hw) & mmt.target.str.startswith("extreme")]
chk(f"EVT--CVaR costs {pct((1 - mh.EVT_C4 / mh[cqr]).min(), 0)}--{pct((1 - mh.EVT_C4 / mh[cqr]).max(), 0)}\\% less than CQR and {pct((1 - mh.EVT_C4 / mh.ACI_norm).min(), 0)}--{pct((1 - mh.EVT_C4 / mh.ACI_norm).max(), 0)}\\% less than ACI", "Huawei EVT vs CQR/ACI")
mh_all = mmt[mmt.dataset == hw]
rr = pd.concat([mh_all.SCP_abs / mh_all.EVT_C4, mh_all.frontier_static / mh_all.EVT_C4]).dropna()
ok(rr.min() >= 1.4 and rr.max() <= 2.45, f"SCP-abs/static 1.4-2.4x on Huawei ({rr.min():.2f}-{rr.max():.2f})")
chk("1.4--2.4 times as much", "SCP-abs/static text")

# ------------------------------------------------------------------ Huawei regions, diagnostic, model choice
reg = E.drop(index=az, level="dataset")
tr = reg.xs("TCN", level="model")
chk(f"{pct(tr.var_exc_099_fixed.min(), 2)}--{pct(tr.var_exc_099_fixed.max(), 2)}\\%", "TCN regional VaR exceedance")
chk(f"({pct(reg.var_exc_099_fixed.min(), 2)}--{pct(reg.var_exc_099_fixed.max(), 2)}\\% across all base models", "all-model regional VaR exceedance")
x3 = tr.loc[["huawei_R1", "huawei_R2", "huawei_R4"]].xi_fixed
chk(f"{x3.min():.2f}--{x3.max():.2f} in R1, R2 and R4", "TCN xi R1/R2/R4")
chk(f"({tr.loc['huawei_R5'].xi_fixed:.3f})", "TCN xi R5")
chk(f"drift ${tr.loc['huawei_R1'].drift_max_ratio:.2f}\\times$", "R1 drift")
chk(f"${tr.loc[hw].drift_max_ratio:.2f}\\times$ the training $P_{{99}}$", "Huawei drift")
chk(f"${E.loc[(az, 'TCN')].drift_max_ratio:.2f}\\times$", "Azure drift")
RR = pd.read_csv(R / "phase4_regions/region_results.csv").set_index(["dataset", "model", "config"])
for rg in ("huawei_R1", "huawei_R4"):
    chk(f"{RR.loc[(rg, 'TCN', 'base')].extreme_sla:.3f}$\\rightarrow${RR.loc[(rg, 'TCN', 'RiskAwareC')].extreme_sla:.3f}", f"{rg} extreme SLA")
hreg = [d for d in RR.index.get_level_values(0).unique() if d != az]
cr = [RR.loc[(d, "TCN", "RiskAwareC")].total_cost / RR.loc[(d, "TCN", "base")].total_cost for d in hreg]
ok(1.05 <= min(cr) and max(cr) <= 2.0, f"TCN regional cost ratio 1.1-2.0 ({min(cr):.2f}-{max(cr):.2f})")
chk("TCN costs 1.1--2.0 times its unbuffered cost", "TCN regional cost ratio text")
ok(all(RR.loc[(d, "TCN", "RiskAwareC")].extreme_sla > RR.loc[(d, "TCN", "base")].extreme_sla for d in hreg), "extreme SLA raised in every series")
MD = pd.read_csv(R / "phase4_regions/model_matched.csv")
cheaper = []
for r in MD.itertuples():
    best = min(MODELS, key=lambda m: getattr(r, m))
    if r.dataset in (az, "huawei_R4", "huawei_R5"):
        ok(best == "TCN", f"TCN cheapest {r.dataset} {r.target_metric}")
    else:
        ok(best in ("Linear_Seasonal", "Seasonal_Naive"), f"LS/SN cheapest {r.dataset} {r.target_metric}")
        cheaper.append(1 - getattr(r, best) / r.TCN)
chk(f"{pct(min(cheaper), 0)}--{pct(max(cheaper), 0)}\\% cheaper", "LS/SN vs TCN")
DG = pd.read_csv(R / "phase5_shift/extreme_diagnostic.csv").set_index(["dataset", "model"]).loc[hw]
d4 = DG.loc[["Reactive", "Seasonal_Naive", "Linear_Seasonal", "TCN"]]
chk(f"{pct(d4.share_cold_in_extreme.min())}--{pct(d4.share_cold_in_extreme.max())}\\%", "diag share range")
chk(f"({DG.loc['TCN'].mean_underpred:.0f} vs.\\ {DG.loc['Reactive'].mean_underpred:.0f}) and Linear Seasonal ({DG.loc['Linear_Seasonal'].mean_underpred:.0f})", "diag underprediction")
chk(f"({DG.loc['Seasonal_Naive'].mean_underpred:.0f})", "diag SN underprediction")
chk(f"({DG.loc['Reactive'].sigma_extreme:.0f} vs.\\ {DG.loc['TCN'].sigma_extreme:.0f} at extremes)", "diag sigma")
chk(f"({DG.loc['Reactive'].buffer_extreme:.0f} vs.\\ {DG.loc['TCN'].buffer_extreme:.0f})", "diag buffer")
ok(DG.loc[["TCN", "Linear_Seasonal"]].effective_lag.ge(5).all(), "TCN/LS lag >= 5")
chk(f"$|E| = {int(DG.loc['TCN'].n_extreme)}$ (${pct(DG.loc['TCN'].n_extreme / 8640, 2)}\\%$)", "Huawei |E|")

# ------------------------------------------------------------------ distribution shift
SM = pd.read_csv(R / "phase5_shift/matched.csv")
sm = SM[SM.target_metric == "extreme_sla"]
ok(len(sm) == 35, "35 shift cases")
meds, nch = [], []
for v in ("trainval", "roll7", "roll14", "expanding"):
    rel = sm[v] / sm.frozen - 1
    meds.append(rel.median())
    nch.append((rel < 0).sum())
chk(f"median {pct(min(meds))}--{pct(max(meds))}\\% more", "recalibration medians")
ok(max(nch) <= 7, f"variants cheaper in at most 7 of 35 ({max(nch)})")
r4 = sm[(sm.dataset == "huawei_R4") & sm.model.isin(["TCN", "Linear_Seasonal", "Seasonal_Naive"])]
s7 = 1 - r4.roll7 / r4.frozen
chk(f"{pct(s7.min(), 0)}--{pct(s7.max(), 0)}\\% cheaper", "R4 roll7")
ok((s7 > 0).all(), "R4 roll7 cheaper for TCN/LS/SN")
VA = pd.read_csv(R / "phase5_shift/variants.csv")
fr = VA[(VA.variant == "frozen") & (VA.alpha.round(4) == 0.99) & (VA.model == "TCN")].set_index("dataset")
chk(f"(VaR exceedance {pct(fr.loc['huawei_R4'].var_exc_rate, 2)}\\%, ES ratio {fr.loc['huawei_R4'].es_ratio:.2f})", "R4 frozen calibration")
chk(f"{pct(fr.var_exc_rate.min(), 2)}--{pct(fr.var_exc_rate.max(), 2)}\\% across the seven series", "frozen TCN VaR range")
v99 = VA[(VA.alpha.round(4) == 0.99) & (VA.model == "TCN") & (VA.variant != "frozen")]
for ds in (hw, "huawei_R1"):
    q = v99[v99.dataset == ds].es_ratio
    chk(f"{q.min():.2f}--{q.max():.2f}", f"refit ES ratio range {ds}")
chk(f"{fr.loc[hw].es_ratio:.2f} and {fr.loc['huawei_R1'].es_ratio:.2f} for the frozen fit", "frozen ES ratios")

# ------------------------------------------------------------------ cost ratio
BE = pd.read_csv(R / "phase2_frontier/breakeven_ratio_vs_C0.csv").set_index(["dataset", "model"])
chk(f"$r^*={BE.loc[(az, 'TCN'), C4]:.1f}{{:}}1$ on Azure and ${BE.loc[(hw, 'TCN'), C4]:.1f}{{:}}1$", "break-even TCN")
chk(f"from {BE[C4].min():.1f}:1 to {BE[C4].max():.1f}:1", "break-even range")
chk(f"({BE.loc[(az, 'TCN'), 'C2_dynamic_gaussian']:.1f}:1 and {BE.loc[(hw, 'TCN'), 'C2_dynamic_gaussian']:.1f}:1)", "break-even C2")
a4, ab = A.loc[(az, "TCN", C4)], A.loc[(az, "TCN", "C0_no_buffer")]
chk(f"{M(a4.cost_r50)} against {ab.cost_r50 / 1e6:.1f}M", "Azure 50:1")
chk(f"{M(a4.cost_r5)} at 5:1", "Azure 5:1")
h4 = A.loc[(hw, "TCN", C4)]
chk(f"{pct(h4.cost_r10 / h0.cost_r10 - 1)}\\% on Huawei", "Huawei 10:1 increase")
chk(f"{h4.cost_r10 / 1e6:.3f}M vs.\\ {h0.cost_r10 / 1e6:.3f}M", "Huawei 10:1 costs")

# ------------------------------------------------------------------ overhead (Phase 6)
BM = pd.read_csv(R / "phase6_benchmark/benchmark.csv")
fw = BM[(BM.dataset == az) & (BM.item == "tcn_forward_batch1_tensor") & (BM.threads == 1)].iloc[0]
chk(f"{fw.median_us / 1e3:.2f}~ms (median; 99th percentile {fw.p99_us / 1e3:.2f}~ms)", "TCN forward latency")
st = BM[(BM.dataset == az) & (BM.item == "controller_step_sigma_buffer_ceil")].iloc[0]
chk(f"{st.median_us:.0f}~$\\mu$s", "wrapper step")
mx = BM[BM.item == "tcn_predict_one_row_frame"].p99_us.max() + BM[BM.item == "controller_step_sigma_buffer_ceil"].p99_us.max()
ok(mx < 4000, f"decision p99 < 4 ms ({mx:.0f} us)")
TR = pd.read_csv(R / "phase6_benchmark/training.csv")
chk(f"{TR.seconds.min() / 60:.1f}--{TR.seconds.max() / 60:.1f}~min", "training time range")

# ------------------------------------------------------------------ revision audit additions (2026-12-04)
# (a) original-fit mismatch visible on TRAINING residuals alone (Azure TCN), vs the consistent fit
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
import rev1_core as rc  # noqa: E402
from models.risk_aware_consistent import causal_rolling_sigma  # noqa: E402
s_tcn = rc.load_series(az, "TCN")
z_tr = s_tcn["eps_tr"][rc.W:] / causal_rolling_sigma(s_tcn["eps_tr"], rc.W)[rc.W:]
r_orig = np.mean(z_tr > rc.evt_K(s_tcn["evt_static"], 0.99)[0])
r_fix = np.mean(z_tr > rc.evt_K(rc.fit_consistent(s_tcn["eps_tr"])[0], 0.99)[0])
chk(f"exceeded {pct(r_orig, 2)}\\% of the time, against {pct(r_fix, 2)}\\% for the consistent fit", "train-only mismatch")

# (b) R1.6: on Huawei Combined the wrapped TCN is weakest on SLA and dominated by wrapped Linear Seasonal
hw_w = {m: H.loc[(hw, m, "RiskAwareC")] for m in MODELS}
ok(min(hw_w, key=lambda m: hw_w[m].request_sla) == "TCN", "TCN lowest Huawei request SLA")
ok(min(hw_w, key=lambda m: hw_w[m].extreme_sla) == "TCN", "TCN lowest Huawei extreme SLA")
ok(max(hw_w, key=lambda m: hw_w[m].cold_units) == "TCN", "TCN most Huawei cold starts")
ls_, tc_ = hw_w["Linear_Seasonal"], hw_w["TCN"]
ok(ls_.total_cost < tc_.total_cost and ls_.request_sla > tc_.request_sla and ls_.extreme_sla > tc_.extreme_sla
   and ls_.cold_units < tc_.cold_units, "wrapped LS dominates wrapped TCN on Huawei")
chk(f"the most cold starts ({c(tc_.cold_units)})", "Huawei TCN cold starts")
chk(f"({ls_.total_cost / 1e6:.2f}M vs.\\ {tc_.total_cost / 1e6:.2f}M; request SLA {ls_.request_sla:.5f} vs.\\ "
    f"{tc_.request_sla:.5f}; extreme SLA {ls_.extreme_sla:.4f} vs.\\ {tc_.extreme_sla:.4f})", "LS vs TCN Huawei")

# (c) Azure comparators: static-sigma frontier cheapest exactly at request targets 0.999 and 0.9999
cols = ["EVT_C4", "SCP_norm", "SCP_abs", "ACI_norm", cqr, "frontier_static", "frontier_dynamic"]
win = {r.target: r[cols].astype(float).idxmin() for _, r in ma.iterrows()}
ok({t for t, w_ in win.items() if w_ == "frontier_static"} == {"request_sla>=0.999", "request_sla>=0.9999"},
   f"static-sigma cheapest at Azure req 0.999/0.9999 ({win})")
ok(len(ma) == 6, "all six Azure targets shown")
chk(f"{pct(sav.min(), 0)}--{pct(sav.max(), 0)}\\% lower cost across the six targets", "CQR range over six targets")
# abstract: Huawei EVT vs CQR at matched extreme SLA; conclusion: same range
evt_cqr = f"{pct((1 - mh.EVT_C4 / mh[cqr]).min(), 0)}--{pct((1 - mh.EVT_C4 / mh[cqr]).max(), 0)}\\%"
chk(f"the EVT buffer is {evt_cqr} cheaper than the conformalized quantile model at matched extreme-event SLA",
    "abstract Huawei vs CQR")
chk(f"(EVT by {evt_cqr})", "conclusion Huawei vs CQR")

# (e) second external review (2026-12-04): EVT vs simpler methods
# absolute split conformal cheaper than EVT at all six Azure targets
s_abs = 1 - ma.SCP_abs / ma.EVT_C4
ok((s_abs > 0).all() and len(s_abs) == 6, f"SCP-abs cheaper than EVT at all six Azure targets ({s_abs.round(3).tolist()})")
abs_rng = f"{pct(s_abs.min(), 0)}--{pct(s_abs.max(), 0)}\\%"
chk(f"is {abs_rng} cheaper than EVT--CVaR at all six Azure targets", "comparators SCP-abs range")
chk(f"plain split conformal prediction at {abs_rng} lower cost", "abstract/limitation SCP-abs range")
chk(f"plain split conformal prediction is {abs_rng} and a conformalized quantile model", "discussion SCP-abs range")
chk(f"plain split conformal prediction {abs_rng} cheaper at the same SLA", "conclusion SCP-abs range")
# sigma-normalized split conformal within 4% of EVT at the Huawei extreme-SLA targets, and cheaper than CQR there
dev = (mh.EVT_C4 / mh.SCP_norm - 1).abs()
ok(dev.max() <= 0.04 and len(mh) == 3, f"Huawei extreme: EVT vs SCP-norm within 4% ({dev.round(3).tolist()})")
ok((mh.SCP_norm < mh[cqr]).all() and (mh.EVT_C4 < mh[cqr]).all(), "Huawei extreme: SCP-norm and EVT both cheaper than CQR")
chk("are within 4\\% of each other", "within-4% text")
chk("is within 4\\% of EVT--CVaR at the extreme-SLA targets", "discussion within-4%")
# at Huawei request SLA >= 0.99, CQR and SCP-norm are cheaper than EVT
r99 = mmt[(mmt.dataset == hw) & (mmt.target == "request_sla>=0.99")].iloc[0]
ok(r99[cqr] < r99.EVT_C4 and r99.SCP_norm < r99.EVT_C4, "Huawei req 0.99: CQR and SCP-norm cheaper than EVT")
chk("at request SLA $\\geq0.99$ both CQR and $\\sigma$-normalized split conformal are cheaper than EVT--CVaR",
    "Huawei req 0.99 text")
# calibration claims at alpha=0.999 and severity rejections at 0.99, read from the table rows in the manuscript
chk("0.999 & 20.97 & 8/8 & 8/8 & 1.02 & 3/8 & 1/8 & 0.46 & 5/8 & 3/8", "calibration row 0.999")
chk("0.99 & 3.72 & 8/8 & 8/8 & 1.08 & 0/8 & 4/8 & 1.19 & 4/8 & 2/8", "calibration row 0.99")
chk("(median ratio 0.46, 5/8 series rejected) while the empirical quantile stays near nominal (1.02)", "0.999 text")
chk("at $\\alpha=0.99$ (2/8 vs.\\ 4/8)", "ES rejections text")

# (d) every figure loads from Figures/ (= graphs/revision1/ uploaded and renamed) and exists there
imgs = [m_.group(1) for line in TEX.splitlines() if not line.lstrip().startswith("%")
        for m_ in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", line)]
ok(len(imgs) == 12, f"12 figures ({len(imgs)})")
ok(all(p.startswith("Figures/") and (ROOT / "graphs/revision1" / p[len("Figures/"):]).exists() for p in imgs),
   "all figures under Figures/ and present in graphs/revision1/")

# ------------------------------------------------------------------ stale strings
for s in ["PHASE 1 BASELINE", "normalized using the standard deviation of the training set",
          "training standard deviation are subsequently frozen", "architecture_diagram_final", "lag window $K=10$",
          "pp. 259--26,", "\nef{", "cold-start penalty) equals", "graphicspath{{../graphs",
          "most of the EVT applications are associated", "In Section II, we describe",
          # second external review
          "designed to target an upper-tail exceedance probability", "to target an upper-tail exceedance probability",
          "a smooth extrapolation beyond the observed sample", "extrapolates beyond the observed sample where",
          "the volatility-scaled EVT buffer is 8--28", "zero touch approach to the prediction orchestration",
          "Justification of Baseline Parameters", "Six models span the complexity spectrum:",
          "The network has 22{,}210 trainable parameters", "Preliminaries and System Model", "Study Background",
          "Section~V-A", "Section~IV,", "Highlights in Science", "IJERT", "Seminar Cloud Computing"]:
    absent(s, "stale (audit)")
for s in ["PLACEHOLDER-PHASE1", "PLACEHOLDER-PHASE2", "PLACEHOLDER-GATE-A", "Phase~1", "Phase 1:", "Phase 2:",
          "Phase 3:", "Phase 4:", "Phase 5:", "Section~VII", "exceedance rate 0.21", "pending multi-seed",
          "tab:bootstrap_ci", "sensitivity_curves", "interaction_plots", "tail_heaviness", "evt_multiplier",
          r"standardize $z = \varepsilon / \sigma_{train}$"]:
    absent(s, "stale")
ok("PLACEHOLDER" not in TEX, "no placeholders remain")
chk("release \\texttt{v13-revision1}", "code availability cites the release tag")

print(f"{N[0] - len(FAIL)}/{N[0]} checks passed")
for f in FAIL:
    print("  FAIL", f)
sys.exit(1 if FAIL else 0)
