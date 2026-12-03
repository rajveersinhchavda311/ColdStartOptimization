# Revision 1, Phase 4: Baseline completion, Huawei R1–R5, uncertainty-aware comparators

Date: 2026-12-03 · Branch `revision-1` · Method: fixed C4 (A2-ii).
Addresses: R1.5 (Static P90 / static baselines), R2.14 (stronger baselines), E2 (R1–R5 never simulated),
R1.6 (Huawei TCN), and it refines the C3/C4 selection criterion (R1.7).

## Scripts, outputs, verification

| step | script | output |
|---|---|---|
| R1–R5 base predictions (6 models) | `phase4_cache_regions.py` | `results/revision1/phase1_calibration/base_preds/huawei_R*/` |
| Quantile-TCN (pinball, τ = .95/.99/.995) | `phase4_quantile_tcn.py` | `results/revision1/phase4_baselines/quantile_tcn/` |
| static baselines + comparators | `phase4_comparators.py` | `static_baselines.csv`, `comparators.csv`, `matched.csv` |
| regions + selection rule | `phase4_regions.py` | `results/revision1/phase4_regions/*.csv` |
| figures | `phase4_plots.py` | `graphs/revision1/phase4/` |
| audit | `audit_phase4.py` | **86/86 PASS** |

Gates:
- R1–R5: retraining reproduces the stored v12 σ_train, ξ and CVaR_z for all 5 models in all 5 regions (difference 0.0).
- Quantile-TCN: the loss shim, with MSE passed through, reproduces the cached TCN exactly (difference 0) on both datasets. Pinball loss is the only change; the frozen `models/tcn.py` is untouched.
- Static P90 equals frozen Phase 1, and EVT_C4(0.99) equals the Phase 2 headline.

## 1. Static baselines (R1.5)

| | cost | request SLA | extreme SLA (P99) | ext. SLA (P95) | cold-start rate |
|---|---|---|---|---|---|
| Azure Static P90 | 370.9M | 0.9925 | 0.865 | 0.929 | 0.151 |
| Azure Static P95 | 351.5M | 0.9967 | 0.896 | 0.962 | 0.077 |
| Azure Static P99 | 508.9M | 0.9998 | 0.976 | 0.998 | 0.0069 |
| Azure Static P99.9 | 1,705.9M | 1.0000 | 1.000 | 1.000 | 0 |
| Azure RiskAwareC(Static P90) | 599.8M | 0.9999 | 0.992 | 0.999 | 0.0051 |
| **Azure RiskAwareC(TCN)** | **487.1M** | **0.99996** | **0.9997** | **0.9997** | **0.0029** |
| Huawei Static P99 | 4.11M | 0.989 | 0.801 | 0.927 | 0.017 |
| Huawei Static P99.9 | 6.17M | 0.995 | 0.917 | 0.970 | 0.0023 |
| Huawei RiskAwareC(Static P90) | 5.20M | 0.997 | 0.942 | 0.979 | 0.0042 |
| **Huawei RiskAwareC(TCN)** | **3.80M** | **0.9964** | **0.940** | **0.976** | **0.0036** |

Static percentiles are dominated: reaching the wrapped TCN's SLA statically needs P99.9-level capacity
(3.5× the Azure cost). The "demand-dispersion" variant RiskAwareC(Static P90) costs 23% (Azure) and
37% (Huawei) more than RiskAwareC(TCN) at a similar or lower SLA. This justifies wrapping a forecaster
rather than Static P90, and answers "revisit the exclusion" with data.

## 2. Uncertainty-aware comparators (R2.14)

All comparators use the same base predictions, simulator and splits. Each is evaluated over a target-level
grid α ∈ [0.90, 0.9995] (`comparators.csv`) and compared at **matched SLA**: the minimum cost to reach a
target (`matched.csv`, `comparators_tcn.png`).

**Calibration (realized P(cold start) at the method's own target).** Methods that target a quantile:
- ACI hits its target almost exactly: TCN 0.99%/0.98% at a 1% target on Azure/Huawei. This is its design guarantee.
- σ-normalized split conformal is close: 0.64% / 0.95%.
- Absolute split conformal under-covers under the Huawei shift: 1.85%.
- Raw Quantile-TCN under-covers: τ = 0.99 gives 1.55% / 1.18%. CQR does not repair this under drift (1.39% / 1.27%), because the validation period was calmer than the test period.

EVT-CVaR at α is an expected-shortfall buffer, not a quantile: its cold-start rate at α = 0.99 is
0.29% / 0.36%, far below 1 − α by design. Comparing methods at the same nominal α is therefore misleading,
and matched SLA is the fair comparison.

**Cost at matched SLA, TCN base (M; lower is better):**

| target | EVT-CVaR (fixed) | split conf. σ-norm | split conf. abs | ACI | CQR(QTCN .99) | static-σ frontier | dynamic-σ frontier |
|---|---|---|---|---|---|---|---|
| Azure ext SLA ≥ 0.99 | 300.2 | 288.9 | 265.9 | 333.8 | **225.7** | 264.2 | 290.8 |
| Azure ext SLA ≥ 0.995 | 353.3 | 391.9 | 316.6 | 381.3 | **268.1** | 315.2 | 353.6 |
| Azure req SLA ≥ 0.9995 | 331.6 | 321.8 | 265.9 | 333.8 | **254.9** | 267.7 | 304.2 |
| Azure req SLA ≥ 0.9999 | 487.1 | 449.7 | 370.1 | 527.5 | 377.3 | **358.7** | 432.5 |
| Huawei ext SLA ≥ 0.90 | 2.61 | 2.51 | 6.15 | 3.24 | 3.19 | 4.79 | **2.48** |
| Huawei ext SLA ≥ 0.93 | 3.31 | 3.33 | — | 4.84 | 4.61 | 6.34 | **3.29** |
| Huawei ext SLA ≥ 0.95 | 4.76 | 4.94 | — | 7.98 | 5.20 | 9.46 | **4.52** |
| Huawei req SLA ≥ 0.99 | 2.20 | 2.03 | 3.28 | 2.17 | 2.07 | 3.15 | **2.02** |
| Huawei req SLA ≥ 0.995 | 3.00 | 3.33 | 6.15 | 4.84 | 3.76 | 5.09 | **2.99** |

("—" = target not reached on the α grid. The EVT and conformal columns are evaluated on the 16-point α grid; the frontiers on a fine K grid.)

**Honest reading:**
- **Stationary Azure: EVT-CVaR is not the cheapest.** EVT-CVaR costs 20–33% more than Quantile-TCN + CQR
  at the same SLA. It learns conditional spread from the features, and on a stable workload that beats a rolling σ.
  At the strictest target, a static-σ buffer is cheapest.
- **Shifted Huawei: the σ_t-scaled family wins.** This means EVT-CVaR, σ-normalized split conformal and the dynamic frontier.
  - EVT-CVaR is 8–28% cheaper than CQR at the extreme-SLA targets and 20% cheaper at request SLA ≥ 0.995. CQR is 6% cheaper at the loosest target (request SLA ≥ 0.99).
  - EVT-CVaR is 19–40% cheaper than ACI at the extreme-SLA targets.
  - Absolute split conformal and static buffers are 2–3× more expensive or cannot reach the target.
- **EVT-CVaR and σ-normalized split conformal are the same family** (σ_t × constant) and lie on the same
  dynamic frontier. They differ only in how a target level maps to the constant (an ES of a GPD tail vs
  an empirical quantile of validation scores), which is the Phase 1 calibration question. EVT's
  distinct contributions are the severity target (ES, not frequency), extrapolation beyond the
  calibration sample, and the tail-index diagnostic, not a cheaper frontier.

## 3. Huawei R1–R5 (fixes E2; generalization)

Fixed method, TCN base, α = 0.99 (full table for all models: `region_results.csv`):

| set | drift (test max / train P99) | ξ v12 → fixed | VaR(0.99) exceedance | cost base → RiskAwareC | extreme SLA base → RiskAwareC | cold-start rate |
|---|---|---|---|---|---|---|
| R1 | 6.82 | 0.358 → 0.321 | 1.00% | 1.94M → 3.28M | 0.405 → 0.893 | 0.44% |
| R2 | 5.00 | 0.501 → 0.393 | 0.86% | 0.50M → 1.00M | 0.413 → 0.925 | 0.28% |
| R3 | 1.29 | 0.154 → 0.112 | 0.87% | 0.049M → 0.081M | 0.837 → 0.998 | 0.16% |
| R4 | 2.85 | 0.545 → 0.423 | 0.61% | 1.02M → 1.57M | 0.602 → 0.998 | 0.02% |
| R5 | 1.42 | 0.015 → 0.050 | 1.05% | 0.124M → 0.136M | 0.723 → 0.980 | 0.32% |
| combined | 5.02 | 0.278 → 0.256 | 0.91% | 2.47M → 3.80M | 0.590 → 0.940 | 0.36% |

- **Calibration generalizes:** TCN VaR exceedance at 0.99 is 0.61–1.05% in every region (nominal 1%).
  Across all models it is 0.09–1.25% in R1–R5, either calibrated or conservative.
- **Heavy tails are regional:** TCN ξ ≈ 0.32–0.42 in R1, R2 and R4, and light in R5 (0.05).
- The buffer raises extreme SLA in every region (e.g. R1 0.41 → 0.89, R4 0.60 → 0.998) at 1.1–2.0× the
  unbuffered cost, which is consistent with the Phase 2 break-even analysis.

## 4. Selection criterion revisited (R1.7)

Phase 2 proposed "static σ for stationary workloads, dynamic σ under drift". The regions give an
out-of-sample test: 35 cases (7 sets × 5 models), cost of dynamic vs static σ at the SLA that RiskAwareC
reaches (`region_matched.csv`, `selection_rule.csv`, `regions_selection.png`).

- Dynamic is cheaper in 60% (request SLA) / 71% (extreme SLA) of cases. The size of the effect tracks the
  **deployment** residual-volatility ratio (Spearman −0.84 request / −0.72 extreme). Static tends to win at
  ratios ≲ 1.2 (Azure, R5, R3 Reactive/Forecast-Only, R4 Reactive). Dynamic wins by 40–60% at ≥ 1.4.
- **This ratio is not observable in advance.** The validation-period ratio has no predictive value
  (Spearman +0.42/+0.49, wrong sign; a threshold rule on it is right in only 29–40% of cases), because the
  Huawei shift happens inside the test window.
- Average regret against the in-hindsight best choice: **always dynamic 4–6%**, always static 42–52%.

**Criterion for the paper:** use dynamic σ (C4) by default. It is cheap insurance: it gives up about 5%
when the workload turns out stationary and saves 40–60% when residual volatility shifts, and the shift
cannot be predicted from validation data. Static σ (C3) is preferable only when stationarity is known by
construction. This replaces the Phase 2 wording ("choose by expected non-stationarity"), which assumed
the drift could be anticipated.

## 5. Which base model to wrap? (claim correction)

Under the fixed method, at a common SLA target (min dynamic-σ cost to reach the request / extreme SLA that
RiskAwareC(TCN) attains at α = 0.99; `model_matched.csv`):

| set | cheapest wrapped model | TCN vs Linear Seasonal |
|---|---|---|
| Azure | **TCN** | −3% to −5% |
| Huawei R4 | **TCN** | −0.7% |
| Huawei R5 | **TCN** | −30% to −35% |
| Huawei combined | Linear Seasonal | +7% to +10% |
| Huawei R1 | Linear / Seasonal Naive | +9% to +11% |
| Huawei R2 | Seasonal Naive | +9% |
| Huawei R3 | Linear Seasonal | +2% to +13% |

The submitted paper's position ("TCN is the best model to wrap") holds on Azure and two regions, but not
across Huawei, where a simple Linear Seasonal model wrapped with the same buffer is 2–13% cheaper at the
same SLA. (The v12 rankings at α = 0.99 already had Linear Seasonal cheapest on Huawei combined.) The
paper should present the buffer as model-agnostic, with the base-model choice mattering less than the
buffer, and not claim TCN superiority on Huawei.

## For the manuscript (Phase 7)

- New table: static baselines (§1) and comparator matched-SLA costs (§2), with `comparators_tcn.png` (request-SLA panels).
- Contribution statement: do not claim EVT is the cheapest. Claim that (i) the ES target maps α to a
  calibrated severity buffer (Phases 1, 3), and (ii) σ_t-scaled buffers are robust under shift, where
  quantile models trained on calmer data under-cover and cost more. On stationary traces a learned
  quantile model is a strong, cheaper alternative, and the paper should say so.
- Base-model claim (§5): soften to "model-agnostic; TCN best on Azure, simple seasonal models competitive on Huawei".
- Huawei regional table (§3) replaces the ξ-only Phase 5 table. The Phase 5 text must change: the ξ
  values move under the fixed fit, and R5 is light-tailed.
- Selection criterion text (§4) and `regions_selection.png`.
- R1.6: RiskAwareC(TCN) is 38% cheaper than RiskAwareC(Reactive) on Huawei (3.80M vs 6.12M), but see §5:
  TCN is not the cheapest wrapped model on the Huawei sets.
