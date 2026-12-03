# Revision 1, Phase 1: Calibration backtest of the EVT-CVaR buffer

Date: 2026-12-03 · Branch `revision-1` · All outputs are new (frozen Phase 1–5 results untouched).

## Question

Reviewers (R1, R2) ask whether EVT is *calibrated* or just a *bigger multiplier* than Gaussian.
Both buffers are b_t = σ_t·K and lie on the same σ×K curve. The question is therefore
whether the K chosen for a stated α delivers that risk level on unseen data.

## Setup

- Standardized test residual z_t = (y_t − ŷ_t)/σ. Predicted VaR multiplier K_VaR(α) and
  ES multiplier K_ES(α) come from EVT (GPD-POT, P90 threshold), Gaussian, or the empirical
  quantile/ES of the fitting residuals (historical simulation).
- α ∈ {0.90, 0.95, 0.975, 0.99, 0.995, 0.999}; 5 base models × {Azure, Huawei combined}.
- Five standardization variants:

| variant | fit residuals scaled by | test residuals scaled by | note |
|---|---|---|---|
| `static` | σ_train | σ_train | ablation C1/C3 |
| `dynamic_deployed` | σ_train | rolling σ_t (W=30) | **the published method** (C2/C4) |
| `dynamic_consist` | rolling σ_t on train | rolling σ_t | McNeil–Frey form, in-sample fit |
| `dynamic_oos` | rolling σ_t on validation | rolling σ_t | McNeil–Frey, out-of-sample fit |
| `static_oos` | σ_val on validation | σ_val | out-of-sample static |

- Tests: Kupiec (unconditional coverage), Christoffersen (independence and conditional coverage),
  one-sided McNeil–Frey ES test (bootstrap), and a moving-block bootstrap 95% CI on the
  exceedance rate (block 60, B=2000, seed 20261203). "Required multiplier" = realized test
  ES of z at α, with a block-bootstrap CI.

Scripts (all in `scripts/revision1/`): `phase1_cache_base_preds.py` → `phase1_calibration.py` →
`audit_phase1.py` → `phase1_plots.py`, `phase1_cost_impact.py`.
Results: `results/revision1/phase1_calibration/`. Figures: `graphs/revision1/phase1/`.

## Verification

- Base predictions re-fitted through the Phase 2 code path match stored diagnostics (all 10 gates; diff ≤ 1.6e-16).
- `audit_phase1.py`: **48/48 PASS**. Reconstructed σ_t = stored σ_t; stored VaR/CVaR reproduced.
  The backtest's P(z > K_ES) equals the simulator's stored cold-start rate for Azure C1–C4
  (exact) and Huawei C4 (within 0.0004, the ceil() rounding).
- `phase1_cost_impact.py`: re-simulating with the stored CVaR_z reproduces Phase 2 `comparison.csv` exactly.

## Findings

### F1. Gaussian is miscalibrated; EVT is not just a bigger multiplier
At every α ≥ 0.975, under **every** standardization, Gaussian is rejected by Kupiec in 8/8
series (Seasonal Naive excluded, see F5) and by the McNeil–Frey ES test in 8/8.
The median realized/nominal exceedance ratio is 2.05× at α=0.975, 3.72× at 0.99, 5.95× at 0.995
and 21× at 0.999. Gaussian ES is under-predicted by about 20–90% (es_ratio 1.2–1.9).
EVT under consistent standardization sits on the diagonal (median ratio 1.00 at 0.95,
1.06 at 0.975, 1.02 at 0.995; es_ratio ≈ 0.95–1.03). See `reliability_tcn.png`.

TCN, α = 0.99 (nominal exceedance rate 0.010):

| dataset | variant | method | K_ES | VaR exc. rate [95% CI] | Kupiec p | ES ratio | MF p |
|---|---|---|---|---|---|---|---|
| Azure | dynamic_deployed | EVT | 4.29 | 0.0208 [0.0184, 0.0238] | <0.001 | 1.09 | <0.001 |
| Azure | dynamic_deployed | Gaussian | 2.67 | 0.0369 [0.0329, 0.0417] | <0.001 | 1.44 | <0.001 |
| Azure | dynamic_consist | EVT | 6.21 | 0.0134 [0.0112, 0.0158] | 0.050 | 0.85 | 1.00 |
| Azure | dynamic_oos | EVT | 7.20 | 0.0112 [0.0091, 0.0136] | 0.46 | 0.76 | 1.00 |
| Azure | static | EVT | 4.29 | 0.0136 [0.0104, 0.0176] | 0.035 | 0.95 | 0.95 |
| Huawei | dynamic_deployed | EVT | 5.46 | 0.0124 [0.0102, 0.0149] | 0.032 | 1.21 | 0.019 |
| Huawei | dynamic_consist | EVT | 6.01 | 0.0091 [0.0073, 0.0115] | 0.42 | 1.28 | 0.010 |
| Huawei | dynamic_deployed | Gaussian | 2.67 | 0.0316 [0.0278, 0.0356] | <0.001 | 1.61 | <0.001 |

### F2. The published method has a standardization mismatch, and it is measurable
The deployed buffer fits the GPD to residuals scaled by the global σ_train and applies it with
rolling σ_t. Dividing by a 30-step rolling σ produces heavier tails: TCN Azure ξ = 0.022
(σ_train scale) vs 0.255 (rolling scale). The test therefore needs a larger multiplier than
was fitted. For Azure TCN at α=0.99 the required ES multiplier is 5.60 [5.24, 6.01], deployed
K_ES = 4.29, consistent K_ES = 6.21 (`multiplier_vs_required.png`). Deployed VaR coverage is
1.8× nominal on Azure (8/8 Kupiec rejections at 0.99). With the consistent fit (in-sample or
OOS), coverage is restored at 0.95–0.995.

Note: because the *buffer* uses K_ES (> K_VaR), the deployed buffer's own exceedance rate
P(z > K_ES) is 0.0115 on Azure TCN and 0.0045 on Huawei TCN, close to or below 1%. The
system's operating point is reasonable, but its nominal α is not the risk level it delivers.

### F3. Calibration ≠ cost: all methods share one cost–SLA frontier
With σ_t fixed, cost and SLA depend only on K. EVT, Gaussian and Empirical differ only in
*which K they assign to a stated α*. Cost impact at α = 0.99 (`cost_impact.csv`):

| | Azure TCN cost | Δ vs deployed | buffer exc. rate | Huawei TCN cost | Δ | buffer exc. |
|---|---|---|---|---|---|---|
| Gaussian (K 2.67) | 2.36e8 | −31% | 0.0291 | 1.93e6 | −44% | 0.0240 |
| deployed EVT | 3.42e8 | 0 | 0.0115 | 3.47e6 | 0 | 0.0042 |
| consistent EVT | 4.87e8 | +42% | 0.0029 | 3.80e6 | +9% | 0.0036 |

Consistent EVT at α = 0.975 (K 4.45, cost 3.53e8, exc. 0.0104) ≈ deployed at α = 0.99.
At a 10:1 cold:idle ratio, the cost-minimizing (newsvendor) exceedance probability is
c_idle/(c_cold + c_idle) = 1/11 ≈ 0.09, so α = 0.99 is an SLA choice, not a cost-optimal one.
This is consistent with the Phase 3 finding that α = 0.95 cuts cost by 30%.

### F4. EVT ≈ empirical quantile at these α levels
Historical simulation is as well calibrated as EVT for α ≤ 0.995 (similar rejection counts).
With 11k (Azure) / 26k (Huawei) fitting points, the empirical tail is well populated. EVT's
advantages are a smooth parametric extrapolation for α where few exceedances exist, a tail-index
diagnostic (ξ), and bootstrap CIs. It is not more accurate in-range. At α = 0.999 (~14 Azure
test exceedances) both are noisy: EVT over-covers on VaR and under-predicts ES.

### F5. Limitations visible in the backtest
- **Huawei ES is under-predicted even when coverage is right** (consistent EVT: rate 0.0091 but
  es_ratio 1.28, MF p = 0.010; Christoffersen cc rejects). The test period has heavier,
  clustered extremes than training (test max = 5.0× train P99). This is a regime shift no
  in-sample tail fit anticipates.
- **Static σ under-covers on Huawei** (0.0172 at 0.99), because test volatility exceeds training
  volatility. Rolling σ fixes the level. This is evidence for the dynamic component.
- **Seasonal Naive (Azure)** fails under any rolling σ (rate 0.21 at 0.99): its errors are a
  persistent bias (test ≈ 3% above prior day), which a rolling std cannot see.
- Exceedance clustering (Christoffersen independence) is rejected at α = 0.90 for all methods, as
  expected for minute-level data.

## What this answers for the reviewers

1. "Is EVT just bigger?" No. Gaussian fails coverage and ES tests everywhere. EVT
   (consistently standardized) passes them at α = 0.95–0.995. The difference is calibration,
   not size.
2. "Is it really McNeil–Frey?" Not as published. The backtest quantifies the mismatch and
   shows that the consistent variant fixes it.
3. "Why EVT and not empirical?" Honest answer: equivalent in-range; EVT gives tail shape,
   extrapolation and uncertainty. Claims should be scoped to that.

## Gate A (decision for Rajveer), mapped to the plan's options

The backtest does not fall cleanly into one case of the plan:
- The **A1 condition holds for the estimator**: EVT is calibrated and Gaussian under-covers everywhere.
- The **published configuration** is miscalibrated because of the σ mismatch (F2). This is
  what A2's fix (ii) addresses.
- The **A3 condition does not hold**: Gaussian is never as good as EVT.

Choices:
- **A1 as-is.** Keep the published method and numbers. Add the backtest and describe the deployed
  K_ES as a buffer with realized exceedance ≈1.15% (Azure) / 0.45% (Huawei), not as α-calibrated.
  No reruns. Weak: it keeps an inconsistency that the backtest now documents.
- **A2(ii) only, recommended.** Fit the GPD on train residuals standardized by the rolling σ_t
  (`dynamic_consist`), so that fit and inference match (true McNeil–Frey form). Keep the A1
  framing ("EVT maps α to the right multiplier; Gaussian needs α ≈ 0.9999x"). Rerun the
  Phase 2/4/5 tables on the fixed method into `results/revision1/`. v12 becomes the "original
  method" ablation row. Cost at α=0.99 rises +42% (Azure) / +9% (Huawei), explained by F3:
  same frontier, α is an SLA choice, and α=0.975 matches the current cost.
- **A2(i)+(ii).** Also fit on validation residuals (`dynamic_oos`). This is not recommended:
  in-sample optimism turned out not to be the problem (in-sample consistent is already calibrated).
  On Azure, OOS over-covers ES (es_ratio 0.76, buffer exceedance 0.05%, cost +65%), and it
  spends the validation split that TCN uses for early stopping.
