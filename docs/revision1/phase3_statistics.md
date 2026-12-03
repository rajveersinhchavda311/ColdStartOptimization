# Revision 1, Phase 3: Statistical validation (seeds, block bootstrap, paired tests)

Date: 2026-12-03 · Branch `revision-1` · Method: fixed C4 (A2-ii, consistent standardization).
Addresses: R1.9 (|E| = 26), R1.10 (seeds / CIs), R2.12 (significance), R2.13 (multiple seeds).

Two different sources of uncertainty are reported separately:
1. **Training randomness** (TCN seed): 10 seeds × 2 datasets. Is the result an artefact of seed 42?
2. **Sampling of the test period** (moving-block bootstrap over time): would the result hold on a
   different stretch of similar traffic?

## Scripts, outputs, verification

| step | script | output |
|---|---|---|
| train TCN × 10 seeds | `phase3_train_seeds.py` | `results/revision1/phase3_seeds/base_preds/` |
| seed statistics | `phase3_seed_stats.py` | `results/revision1/phase3_stats/seed_runs.csv`, `seed_summary.csv` |
| block bootstrap + paired tests | `phase3_bootstrap.py` | `bootstrap_ci.csv`, `paired_differences.csv` |
| audit | `audit_phase3.py` | `audit_results.json`: **82/82 PASS** |

Gates:
- Seed 42 retraining reproduced the cached predictions with **zero** difference on both datasets.
- Seed-42 metrics for all 6 conditions equal the Phase 2 ablation, and the v12 EVT refit equals the stored ξ / CVaR_z.
- Bootstrap point estimates equal the Phase 2 ablation.

Seeds: {42, 1, …, 9}. The seed is set via the module global `models.tcn.SEED`, so the frozen code is unchanged.
Bootstrap: circular moving blocks of 60 and 1440 min, B = 1000, the same indices for all conditions (paired).

## 1. Seed variability (TCN; mean ± sd over 10 seeds, 95% t-interval in brackets)

| Dataset | Condition | Cost (10:1) | Request SLA | Extreme SLA (P99) | Extreme SLA (P95) | Cold-start rate |
|---|---|---|---|---|---|---|
| Azure | C0 none | 371.1M ± 9.5M | 0.98591 ± 0.00044 | 0.9425 ± 0.0021 | 0.9507 ± 0.0012 | 0.495 ± 0.012 |
| Azure | C2 dyn. Gaussian | 235.4M ± 1.9M | 0.99883 ± 0.00004 | 0.9839 ± 0.0006 | 0.9901 ± 0.0003 | 0.0296 ± 0.0009 |
| Azure | C3 static EVT | 360.3M ± 4.9M | 0.99990 ± 0.00001 | 0.9979 ± 0.0002 | 0.9991 ± 0.0001 | 0.0040 ± 0.0003 |
| Azure | C4 v12 | 339.1M ± 2.3M | 0.99967 ± 0.00002 | 0.9944 ± 0.0004 | 0.9971 ± 0.0002 | 0.0124 ± 0.0005 |
| Azure | **C4 fixed** | **487.5M ± 10.1M** [480.3, 494.8] | **0.99997 ± 0.00001** | **0.9998 ± 0.0002** [0.9996, 1.0000] | **0.9997 ± 0.0001** | **0.0028 ± 0.0005** |
| Huawei | C0 none | 2.469M ± 0.043M | 0.9095 ± 0.0020 | 0.582 ± 0.005 | 0.760 ± 0.004 | 0.431 ± 0.010 |
| Huawei | C2 dyn. Gaussian | 1.930M ± 0.009M | 0.9892 ± 0.0002 | 0.856 ± 0.002 | 0.936 ± 0.001 | 0.0237 ± 0.0006 |
| Huawei | C3 static EVT | 3.420M ± 0.034M | 0.9911 ± 0.0001 | 0.843 ± 0.002 | 0.941 ± 0.001 | 0.0080 ± 0.0002 |
| Huawei | C4 v12 | 3.458M ± 0.011M | 0.9959 ± 0.00003 | 0.934 ± 0.001 | 0.973 ± 0.0002 | 0.0041 ± 0.0001 |
| Huawei | **C4 fixed** | **3.722M ± 0.046M** [3.690, 3.755] | **0.9963 ± 0.00005** | **0.9394 ± 0.0006** [0.9390, 0.9399] | **0.9755 ± 0.0003** | **0.0037 ± 0.0001** |

Full table (with C1, min/max, seed-42 values): `seed_summary.csv`.

- **Ranking is seed-invariant.** In all 10 seeds on both datasets, C4 (fixed) has higher request and
  extreme SLA (P99) than C0, C2, C3 and C4-v12, and higher cost than each.
- **Seed 42 is typical.** It lies inside the seed range for every metric. On Huawei it is at the high end
  for C4 cost (3.80M vs mean 3.72M), so the headline Huawei cost is slightly pessimistic.
- **Forecast error** varies little: Azure MAE 16,532 ± 76; Huawei MAE 50.4 ± 0.3.

### EVT parameters across seeds

| | ξ (v12, σ_train fit) | CVaR_z (v12) | ξ (fixed) | CVaR_z (fixed) | VaR exceedance at α=0.99 (fixed) |
|---|---|---|---|---|---|
| Azure | 0.010 ± 0.015 [−0.001, 0.021] | 4.26 ± 0.03 | **0.258 ± 0.015** [0.247, 0.269] | 6.23 ± 0.12 | 0.0140 ± 0.0005 |
| Huawei | 0.274 ± 0.005 | 5.43 ± 0.02 | **0.240 ± 0.007** [0.235, 0.245] | 5.88 ± 0.09 | 0.0095 ± 0.0003 |

- The v12 Azure ξ interval **includes 0**: under the submitted method, Azure's TCN tail was statistically
  indistinguishable from exponential. Under the fixed method, ξ > 0.23 in every seed on both datasets. The
  heavy-tail evidence is now robust to training randomness.
- Calibration holds across seeds: Huawei 0.95% (nominal 1%) in every seed. Azure is 1.34–1.47%, slightly
  above nominal (Phase 1: Kupiec p = 0.05 for seed 42). Report this as mild under-coverage on Azure.

## 2. Block-bootstrap CIs over the test timeline (seed 42, all 5 models)

C4 fixed, TCN (block 60): Azure cost 487.1M [470.3, 505.3]; extreme SLA 0.99973 [0.99911, 1.0];
cold-start rate 0.29% [0.13, 0.45]. Huawei cost 3.80M [3.36, 4.36]; extreme SLA 0.940 [0.904, 0.977];
cold-start rate 0.36% [0.23, 0.49]. All conditions × models × both block lengths: `bootstrap_ci.csv`.

Temporal uncertainty is **much larger** than seed uncertainty (e.g. Huawei TCN extreme SLA: seed sd 0.0006
vs bootstrap sd 0.020). The paper's error bars should therefore come from the bootstrap, and the seed study
should be reported as a robustness check.

On R1.9 (|E| = 26 on Azure): the P99 extreme set gives wide intervals, so every SLA table now also
reports the P95 set (|E| = 288 Azure / 540 Huawei). Conclusions are the same on both sets.

## 3. Paired comparisons (C4 fixed − X; block bootstrap, same resamples)

Significant = 95% CI excludes 0. Counts over the 5 models.

| comparison | Azure (block 60 / 1440) | Huawei (block 60 / 1440) |
|---|---|---|
| vs C0 (no buffer): SLA ↑ | 5/5 on all SLA metrics (both) | 5/5 (both) |
| vs C2 (dyn. Gaussian): SLA ↑ | 5/5 (both) | 5/5 (both) |
| vs C4-v12: SLA ↑ | req 5/5, P95 5/5, P99 4/5 (3/5 at 1440) | 5/5 (both) |
| **vs C3 (static EVT): extreme SLA (P99) ↑** | **0/5** (both) | **3/5 / 4/5** |
| vs C3: cost ↑ | 4/5 (both) | 3/5 / 2/5 |

TCN examples (block 60):
- Huawei C4 − C3: extreme SLA +0.098 [0.036, 0.168], cost +0.41M [0.06, 0.82].
- Azure C4 − C3: extreme SLA +0.0021 [−0.0001, 0.0058] (not significant), cost +128.8M [112.9, 147.4].

**Reading.** On stationary Azure the dynamic buffer buys no significant tail protection over a static EVT
buffer, and it costs more. On shifted Huawei it does buy tail protection. This is the same conclusion as
the Phase 2 frontier (§3 there), reached independently. Note that at α = 0.99, C3 and C4 use different
multipliers (Azure TCN 4.29 vs 6.21), so this paired test compares the two operating points as deployed.
The matched-SLA frontier comparison is the like-for-like one.

**Seed vs bootstrap on C4 vs C3 (Azure).** C4 is higher in all 10 seeds, but the temporal bootstrap CI
includes 0. The gap is consistent across training runs but small compared with the variation across
different stretches of test traffic. The paper should say exactly that.

Wilcoxon signed-rank on per-step cost differences gives p < 1e-11 everywhere. Per-step costs are strongly
autocorrelated, so these p-values overstate significance. They are kept in the CSV, but the paper should
cite the block-bootstrap CIs.

## Caveats

- Azure's test set is 3744 min (2.6 days), so 1440-min blocks give only about 3 distinct blocks per
  resample. Those CIs are too narrow to trust; use block 60 for Azure. Huawei (6 days) supports both.
- Seeds vary only TCN training. The other models are deterministic.
- Bootstrap CIs are conditional on the fitted models (they do not include the refit uncertainty of EVT).
  That uncertainty is covered by the seed study and by `results/analysis/evt_bootstrap_ci.csv` (v12).

## For the manuscript (Phase 7)

- Tables IV/V/VIII–X: report the block-60 bootstrap 95% CI next to each SLA/cost value; add P95-set columns.
- New short subsection "Statistical robustness": the seed table (§1) and the paired-comparison table (§3).
- Ablation text: C4 vs C3 is significant only under drift (Huawei), which supports the Phase 2 selection criterion.
- ξ statement: heavy tail (ξ ≈ 0.24–0.26) in all seeds on both datasets under the fixed method.
- Azure calibration: mild under-coverage (1.4% vs 1%) is stated, not hidden.
