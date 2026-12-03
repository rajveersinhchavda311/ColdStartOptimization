# Revision 1, Phase 2: Fixed method (A2-ii), cost–SLA frontiers, cost ratios, selection criterion

Date: 2026-12-03 · Branch `revision-1` · Gate A decision: **A2(ii)**, fit the GPD on residuals standardized by the
same causal rolling σ_t used at inference (McNeil–Frey form). v12 becomes the "original method" row.

Addresses: R1.1 (cost comparator), R1.2 (full frontiers), R1.4 (α=0.95 ≈ Gaussian), R1.7 (C2/C3/C4 selection),
R2.15 (when EVT helps), R2.18 (cost ratio), and plan items E7/E8.

## What was built

- `models/risk_aware_consistent.py`: `RiskAwareConsistentModel`, a subclass of the frozen `RiskAwareModel`.
  Only `fit()` changes; inference is identical. It is a drop-in for the paper's code listing.
- `scripts/revision1/rev1_core.py`: shared arithmetic path (cached base predictions → σ_t → simulator).
- `scripts/revision1/phase2_frontier.py`: headline tables, ablation, α sweep, dense-K frontier, matched-SLA
  comparison, break-even ratios, Gaussian-equivalent α. `phase2_plots.py`: figures. `audit_phase2.py`: audit.
- Outputs: `results/revision1/phase2_frontier/`, `graphs/revision1/phase2/`.

## Verification

- **36/36 build gates.** v12 RiskAware re-simulation equals `results/phase2/*/comparison.csv` exactly (10 series),
  and the extreme mask equals the stored one. Azure C0–C3 equal `results/phase4/azure/summary.csv`. The consistent
  CVaR_z equals the Phase 1 backtest value. The **model class** (full fit + predict, all non-TCN models, both
  datasets) equals the arithmetic path. TCN is covered by the Phase 1 base-prediction gate (diff ≤ 1.6e-16).
- **Audit 144/144.** Cross-table consistency, cold starts monotone in K, break-even identities, integrity.

## 1. New headline numbers (α = 0.99, 10:1)

| Dataset | Model | v12 K | fixed K | fixed ξ | v12 cost | fixed cost | Δ | fixed req SLA | fixed ext SLA (P99) | ext SLA (P95) | cold-start rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Azure | Reactive | 4.16 | 5.57 | 0.148 | 446.6M | 586.0M | +31% | 0.99997 | 1.0000 | 0.9996 | 0.0021 |
| Azure | TCN | 4.29 | 6.21 | 0.255 | 342.4M | 487.1M | +42% | 0.99996 | 0.9997 | 0.9997 | 0.0029 |
| Huawei | Reactive | 3.80 | 4.01 | −0.102 | 5.81M | 6.12M | +5% | 0.9977 | 0.9599 | 0.9847 | 0.0031 |
| Huawei | TCN | 5.46 | 6.01 | 0.256 | 3.47M | 3.80M | +9% | 0.9964 | 0.9401 | 0.9759 | 0.0036 |

All 5 models: `headline.csv`. Under rolling standardization the TCN tail is clearly heavy on **both** datasets
(ξ ≈ 0.25). On Azure it was ≈ 0.02 under σ_train, so the "Azure is near-Gaussian" story changes.

## 2. One frontier per σ type (R1.2, R1.4, R2.15)

With σ_t fixed, cost and SLA depend only on K. EVT, Gaussian and Empirical therefore lie on the **same** curve and
differ only in **where α lands** (`frontier_extreme_sla.png`, `frontier_request_sla.png`, `frontier_extreme_sla_p95.png`).
So "EVT is better" can only mean that it maps α to the right point. Phase 1 showed that it does. Gaussian
would need these α values to reach the multipliers EVT picks at α = 0.99 (`gaussian_equivalent_alpha.csv`):

| | Azure TCN | Azure Reactive | Huawei TCN | Huawei Reactive |
|---|---|---|---|---|
| fixed EVT K | 6.21 | 5.57 | 6.01 | 4.01 |
| Gaussian α giving the same K | 1 − 7.2e-10 | 1 − 3.4e-8 | 1 − 2.5e-9 | 1 − 8.0e-5 |

Those α values have no operational meaning. This is the answer to R1.4: α = 0.95 under EVT and Gaussian at some α
can produce the same buffer, but only EVT gets there from a stated risk level.

Smallest α giving ≤ 1% cold-start rate (dynamic σ; `matched.csv`): EVT 0.985 (Azure, 4 of 5 models) / 0.975 (Huawei, 4 of 5);
Empirical is similar. **Gaussian never reaches it on Azure** for 4 of 5 models, even at α = 0.99997.

## 3. Static vs dynamic σ at matched SLA → the C2/C3/C4 selection criterion (R1.7, E7/E8)

Minimum cost subject to an SLA target, read off the dense-K frontier (`matched.csv`):

| | target | static σ cost | dynamic σ cost | dynamic vs static |
|---|---|---|---|---|
| Azure TCN | ext SLA ≥ 0.995 | 315.2M | 353.6M | **+12%** |
| Azure TCN | req SLA ≥ 0.9999 | 358.7M | 432.5M | **+21%** |
| Huawei TCN | ext SLA ≥ 0.93 | 6.34M | 3.29M | **−48%** |
| Huawei TCN | req SLA ≥ 0.995 | 5.09M | 2.99M | **−41%** |

Across all 10 model×dataset pairs and all targets: on **Azure**, static σ is cheaper in 29 of 30 comparisons
(+3% to +31%; one case at −1%; Seasonal Naive up to +83%). On **Huawei**, dynamic σ is cheaper at every extreme-SLA
target for every model (−7% to −62%), and at request SLA for all but two near-zero cases.

**Criterion:** dynamic σ pays when the residual volatility in deployment differs from calibration (Huawei: test
max = 5.0× train P99). Under a stationary workload (Azure: 1.10×), a static σ_train buffer reaches the same SLA
more cheaply. Choose the tail model (EVT) for calibration, and the σ type for the expected non-stationarity.
This replaces the deleted selection rule with a statement that is measured on the frontier.
In the paper: C3 is the efficient choice when the workload is stationary, and C4 (fixed) is the robust choice
under drift. C2 is never preferred: same frontier as C4, but its α is miscalibrated.

## 4. Cost ratio (R1.1, R2.18; expands Table XIII)

`ablation.csv` has cost at 5/10/20/50:1 for C0, C1, C2, C3, C4-v12 and C4-fixed, all models, both datasets.
Break-even cold:idle ratio r* at which each buffer costs the same as **no buffer** (`breakeven_ratio_vs_C0.csv`):

| | C1 | C2 | C3 | C4 v12 | C4 fixed |
|---|---|---|---|---|---|
| Azure TCN | 5.9 | 5.7 | 9.6 | 9.1 | 13.4 |
| Azure Reactive | 7.6 | 7.3 | 11.8 | 11.1 | 14.8 |
| Huawei TCN | 7.5 | 7.3 | 14.5 | 14.6 | 16.1 |
| Huawei Reactive | 7.4 | 7.6 | 10.5 | 10.7 | 11.4 |

**Honest consequence:** at the paper's 10:1 ratio the fixed EVT buffer costs *more* than no buffer for most models.
It buys a 120–215× lower cold-start rate for Reactive/TCN (C0 0.44–0.50 → 0.002–0.004). The buffer is an SLA instrument whose total cost
pays off when a cold start costs ≳ 11–16 idle slot-minutes (Reactive/TCN; 4–16 across all models). At 20:1 and 50:1 it is far cheaper than C0 (Azure TCN
50:1: 0.49B vs 1.75B). The paper must present cost this way. It must not claim the wrapper is cheaper at 10:1.
(v12 already needed ≥ 9–15:1, so this is not new, but the fix makes it visible.)

## 5. What changes in the manuscript (for Phase 7)

- Method section: the fit standardizes by rolling σ_t (one equation changes). Code listing → `RiskAwareConsistentModel`.
- Tables IV/V/VIII–X: replace RiskAware rows with the fixed method. Keep v12 as an ablation row ("σ_train-standardized fit").
- Ablation: add C4-fixed. The selection text follows §3 above.
- New figure: frontier (extreme SLA). Request-SLA and P95 versions go to the appendix/supplement.
- Table XIII: add the C2 column, a 50:1 column, and the r* row.
- ξ narrative: TCN tail heavy on both datasets under consistent standardization.
- Abstract/conclusion: frame the cost result through the frontier and r*, not "cheaper".

## Not yet updated (later phases)

- Phase 3 (seeds, bootstrap CIs) runs on the fixed method.
- Huawei R1–R5 regional ξ (Phase 5 table) must be refit with consistent standardization in Phase 4 (R1–R5 simulations).
- Phase 3 sensitivity (α, W, threshold) of the frozen paper is on v12. Re-running the W sweep matters most, because
  W now also enters the fit.
