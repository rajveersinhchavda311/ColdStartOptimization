"""Revision 1 / Phase 7: generate every manuscript table (LaTeX) from the revision-1 result CSVs.

No hand-typed numbers: each table is rendered from results/revision1/** (and the frozen Phase 1 baselines,
which are unchanged by the method fix). Two small additions are computed here on cached base predictions
(no retraining): the POT-threshold sensitivity of the fixed method (theta in {85, 95}) and the mean deployed
buffer on extreme vs normal minutes (replaces the v12 "expected failure" paragraph).

Outputs: results/revision1/phase7_paper/tables/<label>.tex, theta_sensitivity.csv, buffer_extreme.csv
Run from repo root:  py -3.11 scripts/revision1/phase7_paper_tables.py
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "revision1"))
from rev1_core import K_GAUSS_99, MODELS, W, load_series, simulate, evt_K  # noqa: E402
from evaluation.evt import fit_evt_pipeline  # noqa: E402
from models.risk_aware_consistent import causal_rolling_sigma  # noqa: E402

R = ROOT / "results/revision1"
OUT = R / "phase7_paper"
TAB = OUT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
DS = {"azure": "Azure", "huawei_combined": "Huawei Combined"}
LBL = {"Reactive": "Reactive", "Forecast_Only": "Forecast Only", "Seasonal_Naive": "Seasonal Naive",
       "Linear_Seasonal": "Linear Seasonal", "TCN": "TCN"}

H = pd.read_csv(R / "phase2_frontier/headline.csv")
A = pd.read_csv(R / "phase2_frontier/ablation.csv")
FA = pd.read_csv(R / "phase2_frontier/frontier_alpha.csv")
PM = pd.read_csv(R / "phase2_frontier/matched.csv")
BE = pd.read_csv(R / "phase2_frontier/breakeven_ratio_vs_C0.csv")
CL = pd.read_csv(R / "phase1_calibration/calibration_long.csv")
SS = pd.read_csv(R / "phase3_stats/seed_summary.csv")
PD = pd.read_csv(R / "phase3_stats/paired_differences.csv")
BC = pd.read_csv(R / "phase3_stats/bootstrap_ci.csv")
SB = pd.read_csv(R / "phase4_baselines/static_baselines.csv")
CM = pd.read_csv(R / "phase4_baselines/matched.csv")
RE = pd.read_csv(R / "phase4_regions/region_evt.csv")
RR = pd.read_csv(R / "phase4_regions/region_results.csv")
V5 = pd.read_csv(R / "phase5_shift/variants.csv")
M5 = pd.read_csv(R / "phase5_shift/matched.csv")
W5 = pd.read_csv(R / "phase5_shift/w_sensitivity.csv")
D5 = pd.read_csv(R / "phase5_shift/extreme_diagnostic.csv")


# ---------------------------------------------------------------- formatting
def i(x):            # integer with thousands separators (LaTeX-safe)
    return f"{int(round(x)):,}".replace(",", "{,}")


def m(x, d=1):       # millions
    return f"{x / 1e6:.{d}f}M"


def f(x, d=4):
    return f"{x:.{d}f}"


def mm(s):          # text-mode numeric string -> proper minus signs
    return s.replace("-", "$-$")


def pct(x, d=1, sign=True):
    return mm(f"{x * 100:+.{d}f}" if sign else f"{x * 100:.{d}f}") + r"\%"


def num(x, d=2):     # signed decimal in math mode
    return f"${x:+.{d}f}$" if x < 0 else f"{x:.{d}f}"


def write(label, caption, colspec, header, rows, star=False, note=None):
    env = "table*" if star else "table"
    body = [rf"\begin{{{env}}}[!htbp]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering",
            r"\renewcommand{\arraystretch}{1.15}", r"\small" if star else r"\footnotesize",
            rf"\begin{{tabular}}{{{colspec}}}", r"\hline", header + r" \\", r"\hline"]
    for r_ in rows:
        body += [r_ if r_.endswith(r"\hline") else r_ + r" \\", r"\hline"] if r_ != "MID" else []
    body.append(r"\end{tabular}")
    if note:
        body += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\footnotesize {note}}}"]
    body.append(rf"\end{{{env}}}")
    (TAB / f"{label.split(':')[1]}.tex").write_text("\n".join(body) + "\n", encoding="utf-8")


def hrow(ds, model, cfg):
    return H[(H.dataset == ds) & (H.model == model) & (H.config == cfg)].iloc[0]


# ---------------------------------------------------------------- 1/2 wrapped results (Azure, Huawei)
for ds, label, title in [("azure", "tab:phase2_results", "AZURE TEST SET, 3,744 TIMESTEPS"),
                         ("huawei_combined", "tab:huawei_phase2", "HUAWEI COMBINED, 8,640 TIMESTEPS")]:
    rows = []
    for mo in MODELS:
        c, b = hrow(ds, mo, "RiskAwareC"), hrow(ds, mo, "base")
        rows.append(f"RiskAware({LBL[mo]}) & {f(c.request_sla, 5)} & {f(c.extreme_sla)} & {f(c.extreme_sla_p95)} & "
                    f"{i(c.total_cost)} & {i(c.cold_units)} & {f(c.cold_start_rate)} & "
                    f"${(c.cold_units / b.cold_units - 1) * 100:.1f}\\%$")
    v, b = hrow(ds, "TCN", "RiskAware_v12"), hrow(ds, "TCN", "base")
    rows.append(rf"RiskAware(TCN), original fit$^\dagger$ & {f(v.request_sla, 5)} & {f(v.extreme_sla)} & "
                f"{f(v.extreme_sla_p95)} & {i(v.total_cost)} & {i(v.cold_units)} & {f(v.cold_start_rate)} & "
                f"${(v.cold_units / b.cold_units - 1) * 100:.1f}\\%$")
    s = SB[(SB.dataset == ds) & (SB.model == "Static_P90")].iloc[0]
    rows.append(f"Static P90 (unwrapped reference) & {f(s.request_sla, 5)} & {f(s.extreme_sla)} & {f(s.extreme_sla_p95)} & "
                f"{i(s.total_cost)} & {i(s.cold_units)} & {f(s.cold_start_rate)} & --")
    write(label, rf"RISK-AWARE RESULTS, FIXED CALIBRATION ($\alpha=0.99$, $W=30$, $\theta=P_{{90}}$; {title})",
          "|l|c|c|c|c|c|c|c|",
          r"\textbf{Model} & \textbf{Req.\ SLA} & \textbf{Ext.\ SLA (P99)} & \textbf{Ext.\ SLA (P95)} & "
          r"\textbf{Total Cost} & \textbf{Cold Starts} & \textbf{CS Rate} & \textbf{CS Reduction}",
          rows, star=True,
          note=r"$^\dagger$Original (submitted) calibration: GPD fitted on residuals standardized by the global "
               r"$\sigma_{\mathrm{train}}$ but applied with the rolling $\sigma_t$ (Section~\ref{sec:calibration}). "
               r"CS = cold-start; reduction relative to the same unbuffered base model (Table~\ref{tab:phase1_baseline} / "
               r"Table~\ref{tab:huawei_phase1}).")

# ---------------------------------------------------------------- 3 EVT parameters (Azure, fixed fit)
rows = []
for mo in MODELS:
    c = hrow("azure", mo, "RiskAwareC")
    rows.append(f"RiskAware({LBL[mo]}) & {f(c.u)} & {i(c.n_exceed)} & {num(c.xi, 4)} & {f(c.beta)} & {f(c.var_z)} & "
                rf"{f(c.K)} & {c.K / K_GAUSS_99:.2f}$\times$")
write("tab:evt_azure",
      r"EVT PARAMETERS OF THE FIXED CALIBRATION (AZURE; GPD FITTED ON $z_i=\varepsilon_i/\sigma_i^{(W)}$, "
      r"$n=11{,}202$ STANDARDIZED TRAINING RESIDUALS, POT THRESHOLD $u=P_{90}(z)$, $\alpha=0.99$). "
      r"RATIO $=\mathrm{CVaR}_z/K_{\mathrm{Gaussian}}(0.99)$ WITH $K_{\mathrm{Gaussian}}(0.99)=2.6652$.",
      "|l|c|c|c|c|c|c|c|",
      r"\textbf{Model} & $u$ & $N_u$ & $\xi$ & $\beta$ & $\mathrm{VaR}_{0.99}$ & $\mathrm{CVaR}_z$ & \textbf{Ratio}",
      rows, star=True)

# ---------------------------------------------------------------- 4 calibration backtest, TCN alpha = 0.99
rows = []
for ds in DS:
    for var, meth, name in [("dynamic_consist", "Gaussian", "Gaussian"),
                            ("dynamic_deployed", "EVT", r"EVT, original fit$^\dagger$"),
                            ("dynamic_consist", "Empirical", "Empirical (historical simulation)"),
                            ("dynamic_consist", "EVT", r"\textbf{EVT, fixed fit}")]:
        c = CL[(CL.dataset == ds) & (CL.model == "TCN") & (CL.variant == var) & (CL.method == meth)
               & np.isclose(CL.alpha, 0.99)].iloc[0]
        pk = "$<$0.001" if c.p_kupiec < 1e-3 else f"{c.p_kupiec:.3f}"
        pmf = "$<$0.001" if c.p_mf_under < 1e-3 else f"{c.p_mf_under:.3f}"
        rows.append(f"{DS[ds]} & {name} & {f(c.K_VaR, 2)} & {f(c.K_ES, 2)} & {pct(c.rate, 2, False)} "
                    f"[{c.rate_lo * 100:.2f}, {c.rate_hi * 100:.2f}] & {pk} & {f(c.es_ratio, 2)} & {pmf}")
write("tab:calibration",
      r"OUT-OF-SAMPLE CALIBRATION BACKTEST, TCN, $\alpha=0.99$ (NOMINAL VaR EXCEEDANCE 1\%). "
      r"$z_t=\varepsilon_t/\sigma_t$ ON THE TEST SET; 95\% CI FROM A MOVING-BLOCK BOOTSTRAP (BLOCK 60). "
      r"ES RATIO $=$ REALIZED MEAN OF $z$ BEYOND $\mathrm{VaR}$ / PREDICTED $K_{\mathrm{ES}}$ ($>1$: SEVERITY UNDER-PREDICTED).",
      "|l|l|c|c|c|c|c|c|",
      r"\textbf{Dataset} & \textbf{Method} & $K_{\mathrm{VaR}}$ & $K_{\mathrm{ES}}$ & \textbf{VaR exceedance [95\% CI]} & "
      r"\textbf{Kupiec $p$} & \textbf{ES ratio} & \textbf{McNeil--Frey $p$}",
      rows, star=True,
      note=r"$^\dagger$GPD fitted on $\varepsilon/\sigma_{\mathrm{train}}$ and applied with rolling $\sigma_t$ (submitted version).")

# calibration summary across alpha (8 series: 2 datasets x 4 models, Seasonal Naive excluded)
rows = []
cc = CL[(CL.variant == "dynamic_consist") & (CL.model != "Seasonal_Naive")]
for a in [0.95, 0.975, 0.99, 0.995, 0.999]:
    cells = []
    for meth in ["Gaussian", "Empirical", "EVT"]:
        g = cc[(cc.method == meth) & np.isclose(cc.alpha, a)]
        cells.append(f"{g.rate_ratio.median():.2f} & {int((g.p_kupiec < 0.05).sum())}/{len(g)} & "
                     f"{int((g.p_mf_under < 0.05).sum())}/{len(g)}")
    rows.append(f"{a:g} & " + " & ".join(cells))
write("tab:calibration_alpha",
      r"CALIBRATION ACROSS CONFIDENCE LEVELS (8 SERIES: 4 BASE MODELS $\times$ 2 DATASETS, ROLLING-$\sigma_t$ "
      r"STANDARDIZATION). RATIO $=$ MEDIAN REALIZED/NOMINAL VaR EXCEEDANCE; REJ.\ $=$ NUMBER OF SERIES REJECTED AT 5\% "
      r"BY THE KUPIEC (COVERAGE) AND McNEIL--FREY (ES) TESTS.",
      "|c|c|c|c|c|c|c|c|c|c|",
      r"& \multicolumn{3}{c|}{\textbf{Gaussian}} & \multicolumn{3}{c|}{\textbf{Empirical}} & "
      r"\multicolumn{3}{c|}{\textbf{EVT (fixed)}} \\ \hline $\alpha$ & Ratio & Kupiec rej. & ES rej. & Ratio & "
      r"Kupiec rej. & ES rej. & Ratio & Kupiec rej. & ES rej.",
      rows, star=True,
      note=r"Seasonal Naive is excluded: on Azure its error is a persistent level bias that no rolling standard "
           r"deviation captures (all methods fail).")

# ---------------------------------------------------------------- 5 ablation (TCN, both datasets)
COND = [("C0_no_buffer", "C0", "--", "none"), ("C1_static_gaussian", "C1", "static", "Gaussian"),
        ("C2_dynamic_gaussian", "C2", "dynamic", "Gaussian"), ("C3_static_evt", "C3", "static", "EVT"),
        ("C4_v12_dynamic_evt", r"C4 (orig.)$^\dagger$", "dynamic", "EVT"),
        ("C4_dynamic_evt_consistent", r"\textbf{C4 (fixed)}", "dynamic", "EVT")]
rows = []
for key, name, sig, mult in COND:
    cells = [name, sig, mult]
    for ds in DS:
        a = A[(A.dataset == ds) & (A.model == "TCN") & (A.condition == key)].iloc[0]
        cells += [f(a.K, 2), f(a.request_sla, 5), f(a.extreme_sla), f(a.extreme_sla_p95), m(a.total_cost, 1 if ds == "azure" else 3),
                  f(a.cold_start_rate)]
    rows.append(" & ".join(cells))
write("tab:ablation_results_sla_cost",
      r"$2\times2$ ABLATION (TCN; $\alpha=0.99$): MULTIPLIER FAMILY $\times$ VOLATILITY TYPE",
      "|l|c|c|c|c|c|c|c|c|c|c|c|c|c|c|",
      r"& & & \multicolumn{6}{c|}{\textbf{Azure}} & \multicolumn{6}{c|}{\textbf{Huawei Combined}} \\ \hline "
      r"\textbf{Cond.} & $\sigma$ & \textbf{Mult.} & $K$ & Req.\ SLA & Ext.\ P99 & Ext.\ P95 & Cost & CS rate & "
      r"$K$ & Req.\ SLA & Ext.\ P99 & Ext.\ P95 & Cost & CS rate",
      rows, star=True,
      note=r"$^\dagger$Original calibration (GPD on $\varepsilon/\sigma_{\mathrm{train}}$). C1/C3 use $\sigma_{\mathrm{train}}$, "
           r"C2/C4 the rolling $\sigma_t$ ($W=30$). Reactive shows the same pattern (supplementary CSV).")

# ---------------------------------------------------------------- 6 static vs dynamic sigma at matched SLA
rows = []
for ds, kinds in [("azure", ["extreme_sla >= 0.995", "request_sla >= 0.9999"]),
                  ("huawei_combined", ["extreme_sla >= 0.93", "request_sla >= 0.995"])]:
    for k in kinds:
        g = PM[(PM.dataset == ds) & (PM.model == "TCN") & (PM.kind == f"min cost s.t. {k}")].iloc[0]
        d = 1 if ds == "azure" else 2
        tname = k.replace("_sla", " SLA").replace("extreme", "Extreme").replace("request", "Request").replace(">=", r"$\geq$")
        rows.append(f"{DS[ds]} & {tname} & "
                    f"{m(g.static_cost, d)} & {m(g.dynamic_cost, d)} & {pct(g.dynamic_vs_static, 0)}")
write("tab:sigma_matched",
      r"MINIMUM COST TO REACH AN SLA TARGET ON THE STATIC-$\sigma$ AND DYNAMIC-$\sigma$ FRONTIERS (TCN, ANY $K$)",
      "|l|l|c|c|c|", r"\textbf{Dataset} & \textbf{Target} & \textbf{Static $\sigma$} & \textbf{Dynamic $\sigma$} & "
      r"\textbf{Dynamic vs static}", rows)

# ---------------------------------------------------------------- 7 sensitivity (alpha, W, theta)
th_rows = []
buf_rows = []
for ds in DS:
    for mo in MODELS:
        s = load_series(ds, mo)
        sig_tr = causal_rolling_sigma(s["eps_tr"], W)
        z = s["eps_tr"][W:] / sig_tr[W:]
        for th in [85, 90, 95]:
            with contextlib.redirect_stdout(io.StringIO()):
                p = fit_evt_pipeline(z, threshold_percentile=th, alpha=0.99)
            K = evt_K(p, 0.99)[1]
            r = simulate(s["pred"] + s["sig_dyn"] * K, s["actual"], s["ext99"], s["ext95"])
            th_rows.append(dict(dataset=ds, model=mo, theta=th, xi=p["xi"], K=K, **r))
        if True:
            with contextlib.redirect_stdout(io.StringIO()):
                p = fit_evt_pipeline(z, threshold_percentile=90, alpha=0.99)
            buf = s["sig_dyn"] * evt_K(p, 0.99)[1]
            buf_rows.append(dict(dataset=ds, model=mo, buffer_extreme=float(buf[s["ext99"]].mean()),
                                 buffer_normal=float(buf[~s["ext99"]].mean()), sigma_train=s["sigma_train"],
                                 buffer_mean=float(buf.mean())))
TH = pd.DataFrame(th_rows)
TH.to_csv(OUT / "theta_sensitivity.csv", index=False)
BUF = pd.DataFrame(buf_rows)
BUF.to_csv(OUT / "buffer_extreme.csv", index=False)
for ds in DS:   # gate: theta = 90 reproduces the headline
    t = TH[(TH.dataset == ds) & (TH.model == "TCN") & (TH.theta == 90)].iloc[0]
    assert np.isclose(t.total_cost, hrow(ds, "TCN", "RiskAwareC").total_cost, rtol=1e-12), "theta gate failed"

rows = []
spec = [(r"$\alpha$", a, 30, 90) for a in [0.95, 0.975, 0.99, 0.995]] + \
       [("$W$", 0.99, w, 90) for w in [15, 60, 120]] + [(r"$\theta$", 0.99, 30, t) for t in [85, 95]]
for kind, a, w, th in spec:
    cells = [kind, f"{a:g}", str(w), f"$P_{{{th}}}$"]
    for ds in DS:
        if w != 30:
            g = W5[(W5.dataset == ds) & (W5.model == "TCN") & (W5.W == w)].iloc[0]
        elif th != 90:
            g = TH[(TH.dataset == ds) & (TH.model == "TCN") & (TH.theta == th)].iloc[0]
        else:
            g = FA[(FA.dataset == ds) & (FA.model == "TCN") & (FA.sigma == "dynamic") & (FA.method == "EVT")
                   & np.isclose(FA.alpha, a)].iloc[0]
        cells += [f(g.request_sla, 5), f(g.extreme_sla), m(g.total_cost, 1 if ds == "azure" else 3)]
    row = " & ".join(cells)
    rows.append(r"\textbf{" + row.replace(" & ", r"} & \textbf{") + "}" if (a, w, th) == (0.99, 30, 90) else row)
write("tab:sensitivity_analysis",
      r"SENSITIVITY OF THE FIXED METHOD (TCN; ONE FACTOR AT A TIME AROUND $\alpha=0.99$, $W=30$, $\theta=P_{90}$; "
      r"$W$ ENTERS BOTH THE FIT AND INFERENCE)",
      "|c|c|c|c|c|c|c|c|c|c|",
      r"& & & & \multicolumn{3}{c|}{\textbf{Azure}} & \multicolumn{3}{c|}{\textbf{Huawei Combined}} \\ \hline "
      r"\textbf{Factor} & $\alpha$ & $W$ & $\theta$ & Req.\ SLA & Ext.\ SLA & Cost & Req.\ SLA & Ext.\ SLA & Cost",
      rows, star=True)

# ---------------------------------------------------------------- 8 robustness: block bootstrap + seeds (TCN, C4 fixed)
rows = []
MET = [("total_cost", "Total cost", lambda x: m(x, 1), lambda x: m(x, 3)),
       ("request_sla", "Request SLA", lambda x: f(x, 5), lambda x: f(x, 4)),
       ("extreme_sla", "Extreme SLA (P99)", lambda x: f(x, 4), lambda x: f(x, 3)),
       ("extreme_sla_p95", "Extreme SLA (P95)", lambda x: f(x, 4), lambda x: f(x, 4)),
       ("cold_start_rate", "Cold-start rate", lambda x: pct(x, 2, False), lambda x: pct(x, 2, False))]
for key, name, fa, fh in MET:
    cells = [name]
    for ds, fm in [("azure", fa), ("huawei_combined", fh)]:
        b = BC[(BC.dataset == ds) & (BC.model == "TCN") & (BC.condition == "C4_dynamic_evt_consistent")
               & (BC.block == 60) & (BC.metric == key)].iloc[0]
        s = SS[(SS.dataset == ds) & (SS.condition == "C4_dynamic_evt_consistent") & (SS.metric == key)].iloc[0]
        sd = m(s.sd, 1 if ds == "azure" else 3) if key == "total_cost" else (pct(s.sd, 2, False) if key == "cold_start_rate" else f"{s.sd:.5f}")
        cells += [f"{fm(b.point)} [{fm(b.lo)}, {fm(b.hi)}]", f"{fm(s['mean'])} $\\pm$ {sd}"]
    rows.append(" & ".join(cells))
for key, name in [("xi_fixed", r"GPD shape $\xi$"), ("cvar_fixed", r"$\mathrm{CVaR}_z$"),
                  ("var_exc_rate_fixed_099", r"VaR(0.99) exceedance")]:
    cells = [name]
    for ds in DS:
        s = SS[(SS.dataset == ds) & (SS.condition == "C4_dynamic_evt_consistent") & (SS.metric == key)].iloc[0]
        val = (pct(s['mean'], 2, False) + r" $\pm$ " + pct(s.sd, 2, False)) if "exc" in key else \
              f"{s['mean']:.3f} $\\pm$ {s.sd:.3f}"
        cells += ["--", val]
    rows.append(" & ".join(cells))
write("tab:robustness",
      r"STATISTICAL ROBUSTNESS OF RISKAWARE(TCN), FIXED CALIBRATION: POINT ESTIMATE WITH 95\% MOVING-BLOCK "
      r"BOOTSTRAP CI (BLOCK 60 MIN, $B=1000$, SEED 42) AND MEAN $\pm$ SD OVER 10 TCN TRAINING SEEDS",
      "|l|c|c|c|c|",
      r"& \multicolumn{2}{c|}{\textbf{Azure}} & \multicolumn{2}{c|}{\textbf{Huawei Combined}} \\ \hline "
      r"\textbf{Metric} & Block bootstrap & 10 seeds & Block bootstrap & 10 seeds",
      rows, star=True)

# ---------------------------------------------------------------- 9 paired differences (TCN, block 60)
rows = []
CMP = [("C4 - C0_no_buffer", "No buffer (C0)"), ("C4 - C2_dynamic_gaussian", "Dynamic Gaussian (C2)"),
       ("C4 - C3_static_evt", "Static EVT (C3)"), ("C4 - C4_v12_dynamic_evt", "Original fit (C4 orig.)")]
for key, name in CMP:
    cells = [name]
    for ds in DS:
        for met in ["extreme_sla", "total_cost"]:
            p = PD[(PD.dataset == ds) & (PD.model == "TCN") & (PD.comparison == key) & (PD.block == 60)
                   & (PD.metric == met)].iloc[0]
            if met == "total_cost":
                d = 1 if ds == "azure" else 2
                s_ = mm(f"{p['diff'] / 1e6:+.{d}f}M [{p.lo / 1e6:+.{d}f}, {p.hi / 1e6:+.{d}f}]")
            else:
                s_ = mm(f"{p['diff']:+.4f} [{p.lo:+.4f}, {p.hi:+.4f}]")
            sig = (p.lo > 0) or (p.hi < 0)
            cells.append(s_ + ("$^*$" if sig else ""))
    rows.append(" & ".join(cells))
write("tab:paired",
      r"PAIRED DIFFERENCES, RISKAWARE(TCN) FIXED (C4) MINUS COMPARATOR, WITH 95\% MOVING-BLOCK BOOTSTRAP CI "
      r"(BLOCK 60, SAME RESAMPLES FOR BOTH CONDITIONS). $^*$: CI EXCLUDES 0.",
      "|l|c|c|c|c|",
      r"& \multicolumn{2}{c|}{\textbf{Azure}} & \multicolumn{2}{c|}{\textbf{Huawei Combined}} \\ \hline "
      r"\textbf{Comparator} & $\Delta$ Ext.\ SLA (P99) & $\Delta$ Cost & $\Delta$ Ext.\ SLA (P99) & $\Delta$ Cost",
      rows, star=True)

# ---------------------------------------------------------------- 10 static baselines
rows = []
SBN = [("Static_P90", "Static P90"), ("Static_P95", "Static P95"), ("Static_P99", "Static P99"),
       ("Static_P99.9", "Static P99.9"), ("RiskAwareC(Static_P90)", "RiskAware(Static P90)")]
for ds in DS:
    for key, name in SBN:
        s = SB[(SB.dataset == ds) & (SB.model == key)].iloc[0]
        rows.append(f"{DS[ds]} & {name} & {i(s.total_cost)} & {f(s.request_sla, 5)} & {f(s.extreme_sla)} & "
                    f"{f(s.extreme_sla_p95)} & {f(s.cold_start_rate)}")
    c = hrow(ds, "TCN", "RiskAwareC")
    rows.append(f"{DS[ds]} & \\textbf{{RiskAware(TCN)}} & {i(c.total_cost)} & {f(c.request_sla, 5)} & {f(c.extreme_sla)} & "
                f"{f(c.extreme_sla_p95)} & {f(c.cold_start_rate)}")
write("tab:static_baselines",
      r"STATIC PERCENTILE PROVISIONING AND THE WRAPPED DEMAND-DISPERSION VARIANT RISKAWARE(STATIC P90) (FIXED CALIBRATION, $\alpha=0.99$)",
      "|l|l|c|c|c|c|c|",
      r"\textbf{Dataset} & \textbf{Policy} & \textbf{Total Cost} & \textbf{Req.\ SLA} & \textbf{Ext.\ SLA (P99)} & "
      r"\textbf{Ext.\ SLA (P95)} & \textbf{CS Rate}", rows, star=True)

# ---------------------------------------------------------------- 11 comparators at matched SLA (TCN)
rows = []
COLS = [("EVT_C4", "EVT-CVaR"), ("SCP_norm", r"SCP $\sigma$-norm."), ("SCP_abs", "SCP abs."), ("ACI_norm", "ACI"),
        ("CQR(QTCN0.99)", "CQR"), ("frontier_static", r"Static-$\sigma$ frontier"), ("frontier_dynamic", r"Dyn.-$\sigma$ frontier")]
for ds, tg in [("azure", ["extreme_sla>=0.99", "extreme_sla>=0.995", "extreme_sla>=0.999", "request_sla>=0.999",
                           "request_sla>=0.9995", "request_sla>=0.9999"]),
               ("huawei_combined", ["extreme_sla>=0.9", "extreme_sla>=0.93", "extreme_sla>=0.95", "request_sla>=0.99",
                                    "request_sla>=0.995", "request_sla>=0.997"])]:
    for t in tg:
        g = CM[(CM.dataset == ds) & (CM.model == "TCN") & (CM.target == t)].iloc[0]
        vals = [g[k] for k, _ in COLS]
        best = np.nanmin(vals)
        d = 1 if ds == "azure" else 2
        cells = [(r"\textbf{" + f"{v / 1e6:.{d}f}" + "}" if np.isclose(v, best) else f"{v / 1e6:.{d}f}")
                 if np.isfinite(v) else "--" for v in vals]
        metric, lvl = t.split(">=")
        rows.append(f"{DS[ds]} & {'Ext.' if metric.startswith('extreme') else 'Req.'} SLA $\\geq$ {lvl} & " + " & ".join(cells))
write("tab:comparators",
      r"COST (MILLIONS) TO REACH AN SLA TARGET: EVT-CVaR VS.\ UNCERTAINTY-AWARE COMPARATORS (TCN BASE; "
      r"SAME SPLITS AND SIMULATOR; CHEAPEST IN BOLD; -- = TARGET NOT REACHED ON THE LEVEL GRID)",
      "|l|l|c|c|c|c|c|c|c|",
      r"\textbf{Dataset} & \textbf{Target} & " + " & ".join(rf"\textbf{{{n}}}" for _, n in COLS),
      rows, star=True,
      note=r"SCP = split conformal prediction on validation residuals (absolute or $\sigma_t$-normalized scores); "
           r"ACI = adaptive conformal inference ($\gamma=0.005$); CQR = conformalized quantile regression around a "
           r"pinball-loss Quantile-TCN ($\tau=0.99$). Method columns are evaluated on a 16-level grid "
           r"$\alpha\in[0.90,0.9995]$; frontier columns use a fine $K$ grid.")

# ---------------------------------------------------------------- 12 regions (TCN, fixed)
rows = []
for ds, name in [("azure", "Azure"), ("huawei_combined", "Huawei Combined")] + [(f"huawei_R{k}", f"Huawei R{k}") for k in range(1, 6)]:
    e = RE[(RE.dataset == ds) & (RE.model == "TCN")].iloc[0]
    b = RR[(RR.dataset == ds) & (RR.model == "TCN") & (RR.config == "base")].iloc[0]
    c = RR[(RR.dataset == ds) & (RR.model == "TCN") & (RR.config == "RiskAwareC")].iloc[0]
    d = 1 if ds == "azure" else 3
    rows.append(rf"{name} & {e.drift_max_ratio:.2f}$\times$ & {num(e.xi_fixed, 3)} & {e.cvar_fixed / K_GAUSS_99:.2f}$\times$ & "
                f"{pct(e.var_exc_099_fixed, 2, False)} & {m(b.total_cost, d)} $\\rightarrow$ {m(c.total_cost, d)} & "
                f"{f(b.extreme_sla)} $\\rightarrow$ {f(c.extreme_sla)} &{pct(c.cold_start_rate, 2, False)}")
write("tab:regions",
      r"GENERALIZATION ACROSS SEVEN SERIES, RISKAWARE(TCN) WITH FIXED CALIBRATION ($\alpha=0.99$), NO RETUNING",
      "|l|c|c|c|c|c|c|c|",
      r"\textbf{Series} & \textbf{Drift}$^\ddagger$ & $\xi$ & \textbf{Ratio} & \textbf{VaR(0.99) exc.} & "
      r"\textbf{Cost: base $\rightarrow$ wrapped} & \textbf{Ext.\ SLA: base $\rightarrow$ wrapped} & \textbf{CS Rate}",
      rows, star=True,
      note=r"$^\ddagger$Maximum test demand divided by the training $P_{99}$. Ratio $=\mathrm{CVaR}_z/K_{\mathrm{Gaussian}}(0.99)$. "
           r"Nominal VaR exceedance is 1\%.")

# ---------------------------------------------------------------- 13 EVT-to-Gaussian ratio, all 14 pairs
rows = []
for ds, name in [("azure", "Azure"), ("huawei_combined", "Huawei Combined")] + [(f"huawei_R{k}", f"Huawei R{k}") for k in range(1, 6)]:
    r_ = RE[(RE.dataset == ds) & (RE.model == "Reactive")].iloc[0]
    t_ = RE[(RE.dataset == ds) & (RE.model == "TCN")].iloc[0]
    rows.append(rf"{name} & {num(r_.xi_fixed, 4)} & {num(t_.xi_fixed, 4)} & {r_.cvar_fixed / K_GAUSS_99:.2f}$\times$ & "
                rf"{t_.cvar_fixed / K_GAUSS_99:.2f}$\times$")
write("tab:evt_gaussian_ratio",
      r"EVT-TO-GAUSSIAN MULTIPLIER RATIO ($\mathrm{CVaR}_z/K_{\mathrm{Gaussian}}$, $\alpha=0.99$) AND GPD SHAPE, FIXED CALIBRATION",
      "|l|c|c|c|c|", r"\textbf{Dataset} & \textbf{Reactive $\xi$} & \textbf{TCN $\xi$} & \textbf{Reactive Ratio} & "
      r"\textbf{TCN Ratio}", rows)

# ---------------------------------------------------------------- 14 recalibration under shift
rows = []
LBV = [("trainval", "Fit on train + validation"), ("roll7", "Daily refit, last 7 days"),
       ("roll14", "Daily refit, last 14 days"), ("expanding", "Daily refit, expanding")]
for v, name in LBV:
    cells = [name]
    for col in ["extreme_sla", "request_sla"]:
        x = M5[M5.target_metric == col]
        r_ = (x[v] / x.frozen - 1).dropna()
        cells.append(f"{pct(r_.median())} [{pct(r_.min())}, {pct(r_.max())}]")
        cells.append(f"{int((r_ < -1e-9).sum())}/{len(r_)}")
    rows.append(" & ".join(cells))
write("tab:recalibration",
      r"CAUSAL TAIL RECALIBRATION VS.\ THE FROZEN FIT: COST AT THE FROZEN FIT'S OWN SLA ($\alpha=0.99$), "
      r"MEDIAN [MIN, MAX] OVER 35 MODEL $\times$ SERIES CASES (5 BASE MODELS $\times$ AZURE, HUAWEI COMBINED, R1--R5)",
      "|l|c|c|c|c|",
      r"& \multicolumn{2}{c|}{\textbf{Matched extreme SLA}} & \multicolumn{2}{c|}{\textbf{Matched request SLA}} \\ \hline "
      r"\textbf{Variant} & $\Delta$ cost vs.\ frozen & Cheaper & $\Delta$ cost vs.\ frozen & Cheaper",
      rows, star=True,
      note=r"Every variant is causal: a refit at the start of test day $k$ uses only residuals observed before it. "
           r"Cases where a variant never reaches the target on the $\alpha$ grid are excluded from its count.")

# ---------------------------------------------------------------- 15 extreme-step diagnostic (Huawei combined)
rows = []
for mo in ["Reactive", "Seasonal_Naive", "Linear_Seasonal", "TCN"]:
    d_ = D5[(D5.dataset == "huawei_combined") & (D5.model == mo)].iloc[0]
    rows.append(f"{LBL[mo]} & {d_.mean_underpred:.0f} & {d_.mae_extreme:.0f} / {d_.mae_all:.0f} & "
                f"{d_.sigma_extreme:.0f} / {d_.sigma_all:.0f} & {d_.buffer_extreme:.0f} & {d_.effective_lag} & "
                f"{pct(d_.share_cold_in_extreme, 1, False)}")
write("tab:extreme_diag",
      r"BASE-FORECAST BEHAVIOUR ON THE 151 EXTREME MINUTES (HUAWEI COMBINED; INVOCATIONS/MIN; FIXED BUFFER AT $\alpha=0.99$)",
      "|l|c|c|c|c|c|c|",
      r"\textbf{Base model} & \textbf{Mean under-pred.} & \textbf{MAE ext./all} & \textbf{$\sigma_t$ ext./all} & "
      r"\textbf{Buffer at ext.} & \textbf{Lag}$^\S$ & \textbf{Cold units in ext.}",
      rows, star=True,
      note=r"$^\S$Shift $k\in\{0,\ldots,5\}$ minimizing $|\hat d_t-d_{t-k}|$ over the extreme minutes (5 = edge of the tested range).")

# ---------------------------------------------------------------- 16 cost ratio + break-even (TCN)
rows = []
CR = [("C0_no_buffer", "C0 (no buffer)"), ("C2_dynamic_gaussian", "C2 (dynamic Gaussian)"),
      ("C3_static_evt", "C3 (static EVT)"), ("C4_v12_dynamic_evt", r"C4 (original fit)$^\dagger$"),
      ("C4_dynamic_evt_consistent", r"\textbf{C4 (fixed)}")]
BEK = {"C2_dynamic_gaussian": "C2_dynamic_gaussian", "C3_static_evt": "C3_static_evt",
       "C4_v12_dynamic_evt": "C4_v12_dynamic_evt", "C4_dynamic_evt_consistent": "C4_dynamic_evt_consistent"}
for ds in DS:
    for key, name in CR:
        a = A[(A.dataset == ds) & (A.model == "TCN") & (A.condition == key)].iloc[0]
        d = 1 if ds == "azure" else 3
        be = BE[(BE.dataset == ds) & (BE.model == "TCN")].iloc[0][BEK[key]] if key in BEK else np.nan
        rows.append(f"{DS[ds]} & {name} & " + " & ".join(m(a[c], d) for c in ["cost_r5", "cost_r10", "cost_r20", "cost_r50"])
                    + f" & {'--' if np.isnan(be) else f'{be:.1f}:1'}")
write("tab:cost_ratio_sensitivity",
      r"TOTAL COST UNDER ALTERNATIVE COLD:IDLE PENALTY RATIOS AND BREAK-EVEN RATIO $r^*$ AGAINST NO BUFFER (TCN, $\alpha=0.99$)",
      "|l|l|c|c|c|c|c|",
      r"\textbf{Dataset} & \textbf{Condition} & \textbf{5:1} & \textbf{10:1} & \textbf{20:1} & \textbf{50:1} & $r^*$",
      rows, star=True,
      note=r"$r^*$: ratio at which the buffered policy and C0 have equal cost; above $r^*$ the buffer is cheaper. "
           r"$^\dagger$GPD on $\varepsilon/\sigma_{\mathrm{train}}$.")

print("wrote", sorted(p.name for p in TAB.glob("*.tex")))
print(BUF.round(1).to_string(index=False))
print(TH[TH.model.isin(["TCN", "Reactive"])].round(4)[["dataset", "model", "theta", "xi", "K", "total_cost", "request_sla", "extreme_sla"]].to_string(index=False))
