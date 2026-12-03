# Revision 1, Phase 5: Distribution shift, tail recalibration, W sensitivity, extreme-step diagnostic

Date: 2026-12-03 · Branch `revision-1` · Method: fixed C4 (A2-ii).
Addresses: R1.11 (distribution shift / frozen calibration), E6 (TCN vs Reactive on Huawei explained by a
measured diagnostic instead of speculation), and it adds a sensitivity check on the σ window W.

## Scripts, outputs, verification

| step | script | output |
|---|---|---|
| recalibration variants, W sensitivity, diagnostic | `phase5_shift.py` | `results/revision1/phase5_shift/{variants, cvar_path, matched, w_sensitivity, extreme_diagnostic}.csv` |
| figure | `phase5_plots.py` | `graphs/revision1/phase5/recalibration.png` |
| audit | `audit_phase5.py` | **394/394 PASS** |

Gates (70/70, `gates.json`):
- the frozen variant at α = 0.99 reproduces the Phase 2 headline (Azure, Huawei combined) and the Phase 4 region results (R1–R5) exactly, for all 5 models;
- the W = 30 row of the sensitivity run reproduces the frozen variant exactly.

The audit also recomputes every matched cost from `variants.csv`. It checks that cold units fall monotonically in α for every variant, and that the refit schedule is causal: a refit at day k uses only residuals observed before day k, rolling windows hold at most 7 or 14 days, and the expanding fit grows every day.

No base model is retrained: all variants reuse the cached, gate-verified base predictions, and only the buffer adapts.

## Design

Train, validation and test are contiguous minute series, so one residual timeline is built per (set, model): z = ε / σ_roll(W = 30), the same standardization as the fixed fit. Inference always uses the deployed σ_t rule. The variants differ only in where CVaR_z(α) comes from:

| variant | GPD fitted on |
|---|---|
| frozen | train z once (the fixed method, as published in the revision) |
| trainval | train + validation z once (widened calibration) |
| roll7 / roll14 | the last 7 / 14 days of z, refitted at the start of every test day |
| expanding | all z observed so far, refitted at the start of every test day |

The comparison covers 7 sets (Azure, Huawei combined, R1–R5) × 5 models × 16 α levels (0.90–0.9995).

On Azure only about 10.4 days precede the test window, so roll14 coincides with expanding (in the figure the roll14 line lies under the expanding line).

**Comparing variants at a matched SLA.** For each (set, model), the target is the frozen variant's SLA at α = 0.99. Each variant's cost is then the cheapest point on its own α curve that reaches that target. Comparing at a fixed α would confound "a better tail estimate" with "a larger multiplier", which is exactly the reviewers' objection.

The optional OOD volatility guard from the plan (widen the buffer when σ_t > k·σ_train) was not run. The deployed buffer is already proportional to σ_t, so a volatility surge widens it automatically; the guard would only re-introduce a second, untuned multiplier.

## 1. Does refitting the tail help? (R1.11)

Cost relative to the frozen fit at matched SLA, over all 35 model × set cases:

| variant | extreme SLA (P99): median | range | cases cheaper than frozen | request SLA: median | P95 extreme SLA: median |
|---|---|---|---|---|---|
| trainval | +3.2% | −0.3 … +15.0% | 3/35 | +3.3% | +3.2% |
| roll7 | +5.3% | −10.8 … +18.9% | 7/34 | +5.4% | +5.6% |
| roll14 | +4.4% | −5.3 … +15.2% | 6/34 | +4.6% | +4.6% |
| expanding | +2.9% | −0.6 … +21.8% | 3/35 | +2.9% | +2.9% |

Missing cases: R3 Forecast_Only (extreme SLA), plus R3 Reactive (request and P95 extreme SLA), where roll7 and roll14 never reach the frozen SLA anywhere on the α grid.

**No recalibration variant improves on the frozen fit in the typical case.** Every variant costs 3–5% more at the median, and each is cheaper than frozen in at most 7 of 35 cases.

**The frozen fit is already calibrated.** The TCN VaR exceedance at α = 0.99 is:

| | Azure | Huawei combined | R1 | R2 | R3 | R4 | R5 |
|---|---|---|---|---|---|---|---|
| TCN | 1.34% | 0.91% | 1.00% | 0.86% | 0.87% | 0.61% | 1.05% |

Because the buffer is σ_t · CVaR_z, a volatility shift is absorbed by σ_t. The standardized tail z is far more stable than the raw residuals, so a refit mostly re-estimates noise.

Short windows make this worse. A 7-day window holds about 1,000 exceedances above P90, but only about 100 beyond P99. The daily CVaR_z paths jump by up to 0.8 from one day to the next for TCN (figure, left panels; up to 2.5 for other models under roll7), and the cost at matched SLA rises accordingly.

**TCN at α = 0.99** (cost; extreme SLA in parentheses):

| set | frozen | trainval | roll7 | roll14 | expanding |
|---|---|---|---|---|---|
| Azure | 487.1M (0.9997) | 503.3M (0.9999) | 541.0M (1.0000) | 502.1M (0.9999) | 502.1M (0.9999) |
| Huawei combined | 3.798M (0.940) | 3.795M (0.940) | 4.077M (0.944) | 3.833M (0.940) | 3.869M (0.941) |
| R1 | 3.282M (0.893) | 3.248M (0.892) | 3.487M (0.896) | 3.257M (0.891) | 3.326M (0.894) |
| R4 | 1.574M (0.998) | 1.363M (0.997) | 1.015M (0.992) | 1.114M (0.994) | 1.321M (0.997) |

**The exception is R4,** whose frozen fit is over-conservative (VaR exceedance 0.61%, ES ratio 0.63). There the 7-day refit is cheaper at matched extreme SLA for TCN (−8.4%), Linear Seasonal (−10.8%) and Seasonal Naive (−10.5%). Its CVaR_z falls from 8.1 (frozen) to about 5.0–5.6 over the test days (figure, bottom middle).

The longer windows do the opposite on R4: trainval and expanding are up to 15% *more* expensive there (TCN +15.0% / +10.2%). Adaptivity therefore pays only when the training tail was heavier than the deployment tail, and that cannot be known in advance: Phase 4 showed the validation σ ratio does not predict the shift.

**What refitting does not fix.** The expected-shortfall ratio of test z to CVaR_z at α = 0.99 stays above 1 on Huawei combined and R1 under every variant:

| | frozen | variants |
|---|---|---|
| Huawei combined | 1.28 | 1.18–1.26 |
| R1 | 1.45 | 1.34–1.45 |

Exceedances are as frequent as nominal, but their severity is under-estimated. These are unprecedented bursts: Huawei test demand reaches 5.02× the train P99. No window of past residuals contains anything like them, so refitting can raise CVaR_z only after the fact (the roll7 jump on day 4 in the Huawei panels).

On Azure, R3 and R4 the frozen ES ratio is below 1 (TCN 0.63–0.99), so the buffer is conservative there.

**Answer to R1.11.** The fixed method's frozen tail is a deliberate design choice, not an omission:
- the σ_t scaling adapts the buffer to volatility shift in real time;
- the tail shape is estimated once on enough data for a stable GPD fit;
- causal daily refitting (7 days, 14 days or expanding) and a widened train+val calibration were tested, and they cost a median 3–5% more at the same SLA;
- they help only where the training tail was heavier than the test tail (R4);
- they do not cure the under-estimated severity of unprecedented bursts.

## 2. Sensitivity to the σ window W

The GPD is fitted and the buffer applied with the same W in each run, at α = 0.99, with TCN as the base model.

| set | W = 15 | W = 30 (method) | W = 60 | W = 120 |
|---|---|---|---|---|
| Azure cost (ext. SLA) | 559.2M (1.0000) | 487.1M (0.9997) | 382.9M (0.9990) | 377.0M (0.9977) |
| Huawei combined | 3.949M (0.947) | **3.798M** (0.940) | 3.905M (0.937) | 4.322M (0.922) |
| R1 | 3.324M (0.897) | **3.282M** (0.893) | 3.389M (0.900) | 3.951M (0.883) |
| R4 | 1.873M (0.994) | 1.574M (0.998) | 1.436M (0.997) | 1.382M (0.994) |

**Calibration is robust to W:** TCN VaR exceedance stays at 0.50–1.36% across all W and sets.

**Cost is sensitive to W, and the sensitivity is set-dependent:**
- On stationary Azure a longer window is cheaper: W = 60 costs 21% less than W = 30, with an extreme SLA of 0.999.
- On shifted Huawei combined and R1, W = 30 is the cheapest; W = 120 costs 14–20% more and loses SLA, because a slow σ reacts late to bursts.

W = 30 is therefore a reasonable choice that is not universally optimal. The paper should report W as a tuning parameter with this table, not claim it is optimal.

(The v12 Phase 3 sensitivity, run on the original method, found W "cost-neutral". That no longer holds for the fixed method, where W enters both the fit and the deployment.)

## 3. Extreme-step diagnostic (fixes E6)

The diagnostic covers the steps where demand exceeds the train P99, using the base forecast and the frozen buffer at α = 0.99.

| Huawei combined (151 extreme steps) | Reactive | Linear Seasonal | TCN |
|---|---|---|---|
| mean under-prediction at extremes | 543 | 397 | 374 |
| MAE at extremes / overall | 595 / 115 | 399 / 59 | 375 / 50 |
| σ_t at extremes / overall | 224 / 175 | 137 / 83 | 125 / 72 |
| buffer at extremes | 897 | 702 | 748 |
| share of all cold units falling in extreme steps | 95.9% | 88.0% | 90.5% |
| effective lag* | 1 | 5 | 5 |

\* Effective lag: the k ∈ {0,…,5} that minimises |forecast_t − demand_{t−k}| over the extreme steps; 5 is the edge of the tested range.

Measured facts that replace the speculative §VII-E/§VIII-C narrative:
1. **No base model anticipates bursts.** Every model under-predicts extreme minutes by a large margin (mean signed error ≈ MAE, i.e. almost always under). On Huawei combined, 84–97% of all cold-start units across the five models occur in just 151 extreme minutes (1.75% of the 8,640-minute test window); on R2 and R4 the share is 93–100%.
2. **TCN is not the weak link at the extremes:** it under-predicts bursts less than Reactive (374 vs 543) and Linear Seasonal (397); only Seasonal Naive is lower (315, lag 0: the same minute yesterday is the one input that partly anticipates a recurring daily burst; to be confirmed before it goes into the paper). Reactive copies the previous minute (lag 1 by construction). TCN and Linear Seasonal respond to bursts with a lag of at least 5 minutes on Huawei combined and R1. On Azure, R3 and R5 the TCN lag is 1, and on R2 it is 4.
3. **The buffer, not the forecast, carries extreme SLA.** Reactive gets a larger buffer at extremes (897 vs 748) only because its own errors inflate σ_t. That is why Reactive buys a higher extreme SLA (0.960 vs 0.940) at 1.61× the TCN cost (Phase 2: 6.12M vs 3.80M), and it is the trade-off to report instead of "inertia" or "z-score anchoring".
4. **On Azure the picture differs.** Its 26 extreme steps hold 0–10% of cold units: Azure test demand stays within 1.10× the train P99, so cold starts come from ordinary minutes rather than bursts.

## For the manuscript (Phase 7)

- **New paragraph in §VII/§VIII, "Robustness to distribution shift".** Use the recalibration table (§1, condensed to medians plus the R4 exception), the ES-ratio finding, and the figure `graphs/revision1/phase5/recalibration.png`.
  - Frame it as: "σ_t absorbs volatility shift; tail refitting does not pay on average; residual risk = unprecedented bursts".
  - Add to Limitations: "the severity of bursts beyond anything in training is under-estimated (ES ratio 1.28 on Huawei), which no causal refit can anticipate".
- **W sensitivity table** in the sensitivity section, replacing the v12 "W is cost-neutral" statement.
- **Rewrite E6 with the §3 diagnostic table.**
  - Remove the "mean-reverting inertia" and "z-score anchoring" explanations, and the "higher ξ leaves its buffer more exposed" sentence.
  - State instead: no model anticipates bursts, TCN under-predicts bursts less than Reactive, and the buffer carries extreme SLA.
- **Response to R1.11:** "we implemented and evaluated causal rolling (7- and 14-day) and expanding daily EVT refits and a train+validation calibration; at matched SLA they cost a median 3–5% more than the frozen fit, which is already calibrated (TCN VaR exceedance 0.61–1.34% across 7 series), because the σ_t scaling absorbs volatility shift; refitting helps only on R4."
