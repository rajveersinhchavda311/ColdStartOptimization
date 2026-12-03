# Revision 1, Phase 6: Wall-clock benchmark (R2.6) and the real-platform decision (R2.16)

Date: 2026-12-03 · Branch `revision-1` · Method: fixed C4 (α = 0.99, W = 30), TCN base model.

## Scripts, outputs, verification

| step | script | output |
|---|---|---|
| benchmark | `phase6_benchmark.py` | `results/revision1/phase6_benchmark/{benchmark, training}.csv`, `env.json`, `gates.json` |
| audit | `audit_phase6.py` | **14/14 PASS** |

Gates (6/6):
- the retrained TCN (seed 42) reproduces the cached test predictions exactly (difference 0) on both datasets;
- the network has **22,210 parameters**, as the paper states;
- a streaming implementation of the online controller (one minute at a time: residual → rolling σ_t → buffer → ceil) reproduces the simulator's vectorized provisioning on every test minute (0 mismatches of 3,744 Azure / 8,640 Huawei). The simulated policy is therefore exactly the policy a controller would run online.

Machine: laptop CPU (AMD Ryzen 7 4800H, 8 cores / 16 threads), Python 3.11.6, PyTorch 2.9.1 (CPU), no GPU. Background load was not controlled, so the timings are indicative. Each latency is the median / p99 of 3,000 repetitions after warm-up (1,000 for the one-row predict).

## 1. Online cost per provisioning decision (every 60 s)

| component | Azure: median / p99 | Huawei: median / p99 |
|---|---|---|
| TCN forward pass, batch 1, raw tensors (1 thread) | 1.35 / 1.65 ms | 1.35 / 1.55 ms |
| TCN forward pass, batch 1, raw tensors (8 threads) | 1.45 / 2.01 ms | 1.45 / 1.99 ms |
| TCN `predict` on a one-row data frame, incl. pandas (1 thread) | 2.10 / 2.59 ms | 2.09 / 2.58 ms |
| wrapper step: residual, rolling σ_t over W = 30, buffer, ceil | 23 / 36 µs | 24 / 31 µs |
| TCN batch inference over the test split, per step (8 threads) | 14 µs | 14 µs |

**One complete decision takes under 4 ms even at p99** (one-row predict with 8 threads, 3.5 ms, plus the wrapper step), i.e. **< 0.01% of the one-minute provisioning step**.

The EVT–CVaR wrapper itself adds about 24 µs per decision, under 2% of the TCN forward pass, and its cost is constant in time: a fixed window of 30 values and a frozen scalar CVaR_z. A single thread is faster than eight for batch-1 inference, so a controller needs no more than one core.

## 2. Offline costs

| component | Azure | Huawei combined |
|---|---|---|
| TCN training (early stopping), 11 runs*: min / median / max | 119 / 185 / 214 s | 115 / 148 / 206 s |
| GPD maximum-likelihood fit (POT at P90), 7-day window (10,080 z) | 9.7 ms | 9.3 ms |
| full calibration on train: rolling σ (Python loop) + GPD fit | 0.20 s (11,202 z) | 0.46 s (25,890 z) |

\* Run 1 is this phase's retraining with seed 42 (197 s Azure / 184 s Huawei); runs 2–11 are the 10 Phase 3 seed runs, using the same code path.

The GPD fit is about 10 ms; nearly all of the calibration time is the unoptimized rolling-σ loop. A daily 7-day refit, as in Phase 5, would cost about 10 ms per function per day, so even the adaptive variants carry no material compute burden. They were rejected in Phase 5 on cost-at-matched-SLA grounds, not on compute.

## 3. Real-platform validation (R2.16): not run

As the plan recommends, we do **not** replay the traces on Knative or OpenWhisk:
- a faithful replay of 2.44B Azure invocations, or of the Huawei trace, needs a cluster sized for production concurrency. A down-scaled replay changes the very tail behaviour the paper studies;
- the paper's contribution is the provisioning decision (how many instances to pre-warm), not the platform mechanics. The decision is now shown to be exactly reproducible online (gate above) and computationally negligible (§1);
- cold-start *latency* in seconds depends on runtime, image size and platform, so it cannot be inferred from a replay on one testbed either.

The manuscript instead:
- states the simulation scope plainly (Part 1 already softens the claims);
- reports cost in abstract cold/idle units with the ratio-sensitivity analysis;
- lists live-platform validation as future work.

## For the manuscript (Phase 7)

- **Replace the last two sentences of §V-B "Online Computational Complexity"** with measured numbers, for example:

  > "Measured on a laptop CPU (AMD Ryzen 7 4800H, PyTorch 2.9.1, one thread), a TCN forward pass takes 1.35 ms (median; p99 1.65 ms) and the wrapper's σ_t update, buffer and rounding take 23 µs, so one provisioning decision costs under 4 ms at the 99th percentile, below 0.01% of the one-minute control interval. Offline, TCN training takes 1.9–3.6 min and a GPD fit about 10 ms."

  Keep the existing O(W) argument; the parameter count 22,210 is verified.
- **Limitations:** "evaluation is a deterministic trace replay; the simulated policy is exactly the online policy (verified minute-by-minute), but live-platform cold-start latency and orchestration effects are not measured."
- **Response to R2.6:** the measured overhead table, plus the gate showing that the online controller equals the simulated policy.
- **Response to R2.16:** state the decision and its reasons (§3) explicitly, as the plan requires.
