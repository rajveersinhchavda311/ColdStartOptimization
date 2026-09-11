# Dynamic Risk-Aware Provisioning for Serverless Cold-Start Minimization Using Extreme Value Theory and Conditional Value-at-Risk

---

## Abstract

Cold starts in serverless computing degrade request latency and violate service-level agreements when provisioned capacity falls below instantaneous demand. This paper presents a dynamic risk-aware provisioning framework that wraps any base demand forecaster with an adaptive safety buffer calibrated through Extreme Value Theory (EVT) and Conditional Value-at-Risk (CVaR). The framework fits a Generalized Pareto Distribution (GPD) to standardized forecast residuals via the Peaks-Over-Threshold (POT) method, yielding a tail-calibrated multiplier that scales with rolling local volatility. A deterministic timestep-by-timestep simulator evaluates six forecasting baselines — including a Temporal Convolutional Network (TCN) — under a 10:1 cold-start-to-idle cost ratio. On the Azure Functions 2019 trace (3,744 test timesteps, 2.44 billion total requests), the proposed RiskAware(TCN) model reduces cold starts by 97.8% (from 34,377,188 to 741,901) while simultaneously decreasing total provisioning cost by 7.8% (from 371.4M to 342.4M), achieving a request-level service-level agreement of 0.9997. Sensitivity analysis across 30 hyperparameter configurations confirms robustness (all request SLAs exceed 0.99). A 2×2 factorial ablation decomposes the buffer into EVT-versus-Gaussian multiplier and dynamic-versus-static volatility components, isolating the EVT contribution as concentrated in extreme-event protection. External validation on the Huawei Cloud trace (8,640 test timesteps across seven dataset configurations) demonstrates 95–99% cold-start reduction with zero methodological modification. Across all 14 model–dataset combinations, the EVT-derived CVaR consistently exceeds the Gaussian equivalent at the same confidence level by a factor of 1.07–2.95, confirming that serverless forecast errors exhibit heavy-tailed behavior that the Gaussian assumption systematically underestimates.

## Index Terms

Cold start optimization, conditional value-at-risk, extreme value theory, serverless computing, temporal convolutional network

---

## I. INTRODUCTION

### A. Context and Motivation

Serverless computing has emerged as a dominant paradigm in cloud infrastructure, enabling developers to deploy stateless functions that are instantiated on demand and billed per invocation [1]. Major platforms — including AWS Lambda, Azure Functions, Google Cloud Functions, and Huawei FunctionGraph — collectively serve billions of function invocations daily [2]. The defining operational promise of serverless computing is automatic scaling: the platform provisions function instances to meet demand without manual capacity planning.

This promise is undermined by the *cold-start problem*. When a function invocation arrives and no pre-initialized instance is available, the platform must allocate a container, load the runtime, and initialize the function code — a process that adds hundreds of milliseconds to seconds of latency [3]. Cold starts are not merely a latency concern; they represent a *reliability failure* in which provisioned capacity is insufficient to meet demand. In latency-sensitive applications such as API gateways, real-time inference, and IoT event processing, cold starts can cascade into SLA violations, degraded user experience, and revenue loss [4].

The fundamental challenge is that proactive provisioning requires demand forecasting, and demand forecasts inevitably contain errors. The critical question is not whether forecast errors will occur, but how to size a safety buffer that absorbs the errors at an acceptable cost. Over-buffering wastes resources through idle capacity; under-buffering permits cold starts. The optimal buffer size depends critically on the *tail behavior* of the forecast-error distribution — specifically, on the probability of extreme under-predictions.

### B. The Heavy-Tail Hypothesis

A central premise of this work is that serverless demand forecast errors exhibit heavy-tailed distributions — distributions whose tails decay more slowly than the Gaussian distribution. If this hypothesis holds, then the standard practice of sizing safety margins using Gaussian assumptions (e.g., $\mu + k\sigma$ with $k = 2$ or $3$) systematically underestimates the probability of large forecast errors, producing cold starts precisely during the demand spikes where reliable service matters most. Crucially, the appropriate comparison is at a *matched confidence level*: we contrast the EVT-derived tail risk against the Gaussian tail risk at the same $\alpha = 0.99$, so that any difference reflects distributional shape rather than a difference in confidence target (Section III).

Heavy tails in workload data are well-documented in adjacent domains. Internet traffic volumes follow long-range-dependent processes with Pareto-distributed bursts [6]. CPU utilization traces from production clusters exhibit power-law tails [7]. Financial returns — the domain where EVT-based risk management was pioneered — are universally acknowledged to be heavy-tailed [8]. However, the specific question of whether *forecast residuals* (as opposed to raw demand values) in serverless workloads exhibit heavy tails has not been systematically investigated.

This paper addresses this gap directly. By fitting GPD models to forecast residuals across two cloud providers, seven dataset configurations, and five forecasting methods, this work establishes empirically that heavy tails are a consistent feature of serverless forecast errors — and that ignoring them leads to materially under-buffered provisioning.

### C. Problem Statement

Serverless computing platforms must provision function instances in advance of incoming requests. When provisioned capacity is insufficient, excess requests incur cold starts — initialization delays that degrade latency and reduce platform reliability. Conversely, over-provisioning wastes computational resources. The provisioning problem is therefore a cost–reliability trade-off: minimizing cold starts (underprovision penalty) while controlling idle capacity (overprovision waste).

Demand forecasting alone is insufficient for this task because forecast errors exhibit heavy-tailed distributions. Gaussian-based safety margins systematically underestimate the probability of extreme forecast errors, leading to cold starts precisely during demand spikes — the timesteps where service reliability matters most.

### D. Objectives

The technical objectives of this work are:

1. Establish a spectrum of forecasting baselines spanning zero-parameter rules to trained deep learning models, evaluated under a deterministic provisioning simulator.
2. Design a model-agnostic risk-aware wrapper that adds a dynamic safety buffer calibrated via EVT and CVaR to any base forecaster.
3. Quantify the improvement in request-level and extreme-event service-level agreements (SLAs) and total provisioning cost.
4. Validate robustness via sensitivity analysis over the hyperparameter space.
5. Decompose the contribution of each buffer component via factorial ablation.
6. Demonstrate cross-dataset generalization without methodological modification.

### E. Contributions

The specific technical contributions of this paper are:

- A dynamic EVT-CVaR provisioning wrapper that reduces cold starts by 88–98% across five base forecasting models on the Azure trace while maintaining or reducing total cost.
- Empirical evidence that serverless forecast-error tails are heavy: at a matched confidence level, the EVT-derived CVaR exceeds the Gaussian equivalent by 1.07× to 2.95× across 14 model–dataset combinations.
- A 2×2 factorial ablation that isolates the independent contributions of tail-aware multiplier selection (EVT vs. Gaussian) and adaptive volatility estimation (dynamic vs. static), showing that the EVT contribution is concentrated in extreme-event protection.
- Cross-provider validation: the frozen Azure methodology applied to seven Huawei Cloud dataset configurations achieves 95–99% cold-start reduction with zero parameter modification.
- A fully reproducible experimental pipeline with deterministic seeds, frozen data splits, and automated leakage and correctness verification at every phase.

### F. Paper Organization

The remainder of this paper is organized as follows. Section II surveys related work on cold-start mitigation, demand forecasting, and EVT applications in computing. Section III provides the theoretical background on EVT, GPD, and CVaR. Section IV details the proposed methodology, including system architecture, algorithmic implementation, and data processing. Section V describes the experimental setup. Section VI presents the results across five experimental phases. Section VII discusses the findings, their implications, and limitations. Section VIII concludes the paper.

---

## II. RELATED WORK

### A. Cold-Start Mitigation in Serverless Computing

Cold-start mitigation strategies in serverless computing can be broadly categorized into platform-level optimizations, container reuse policies, and proactive provisioning. Platform-level approaches include lightweight isolation mechanisms such as Firecracker microVMs [3], which reduce container initialization time from seconds to sub-100 ms. Checkpoint-restore and snapshot techniques enable capturing an initialized container and restoring it for subsequent invocations, reducing runtime initialization overhead [9]. Language-specific optimizations — such as ahead-of-time native-image compilation for JVM-based functions — reduce code-loading latency [10].

Container reuse policies extend the lifetime of idle containers through keep-alive timers, reducing cold-start frequency at the expense of increased memory consumption. Shahrad et al. [2] analyzed the Azure Functions 2019 trace — the same trace used in this work — and reported that platform-wide cold-start rates vary substantially with function invocation frequency, with infrequently invoked functions experiencing the highest rates; they further proposed a histogram-based predictive pre-warming policy that anticipates invocations from past arrival patterns.

Proactive provisioning approaches predict future demand and pre-warm function instances accordingly. Predictive elastic-scaling systems forecast aggregate resource demand and scale ahead of load [13], and predictive autoscaling using learned workload models has been studied extensively in cloud environments [14]. However, these approaches typically evaluate forecasting accuracy (RMSE, MAE) rather than downstream provisioning outcomes (cold starts, SLA, cost), leaving a gap between prediction quality and operational impact.

The present work differs from these approaches in two respects. First, it operates at the provisioning *buffer* level rather than the forecaster level: the EVT-CVaR wrapper is model-agnostic and can enhance any base forecaster without retraining. Second, it evaluates provisioning outcomes directly through a deterministic simulator, connecting forecast quality to cold starts and cost through an explicit cost function.

### B. Demand Forecasting for Cloud Workloads

Demand forecasting for cloud workloads has employed methods ranging from simple heuristics to deep learning architectures. Auto-scaling policies in production systems commonly use reactive thresholds with cooldown periods [12]. More sophisticated approaches apply predictive resource-scaling models to workload time series [13], exponential smoothing for short-horizon prediction [15], and the seasonal-naive baseline that exploits diurnal periodicity [16].

Deep learning architectures have been increasingly applied to workload forecasting. Temporal Convolutional Networks (TCNs) [11] offer advantages over recurrent architectures for time-series forecasting: parallelizable training, stable gradient flow through dilated causal convolutions, and flexible receptive-field control through dilation factors. Bai et al. [11] demonstrated that TCNs match or exceed recurrent networks on standard sequence-modeling benchmarks. This work employs a TCN as its highest-capacity baseline and demonstrates that even with strong forecasting performance, the TCN still produces heavy-tailed residuals that require EVT-calibrated buffering — a result that underscores the distinction between forecasting accuracy and provisioning reliability.

### C. Extreme Value Theory in Computing and Risk Management

Extreme Value Theory provides a principled mathematical framework for modeling the tail behavior of distributions, with origins in hydrology, structural engineering, and finance [8]. The Fisher–Tippett–Gnedenko theorem establishes that block maxima converge to one of three extreme value distributions, while the Pickands–Balkema–de Haan theorem [17], [18] underpins the Peaks-Over-Threshold approach used in this work, showing that exceedances over high thresholds follow a Generalized Pareto Distribution regardless of the parent distribution.

In financial risk management, CVaR — also called Expected Shortfall — has become a standard tail-risk measure precisely because it captures information about losses beyond the VaR quantile that VaR itself ignores [19], [20]. The combination of EVT and the POT method for estimating tail risk in heteroscedastic time series was formalized by McNeil and Frey [21], whose two-stage approach (volatility filtering followed by GPD fitting of standardized residuals) directly inspires the design in this paper. The application of EVT to computing systems is comparatively recent; tail latency, in particular, is a recognized first-order concern in large-scale services [5].

The present work adapts the EVT-CVaR framework from financial risk management to serverless provisioning. The key insight is that forecast residuals (the difference between predicted and actual demand) play a role analogous to financial returns: both exhibit heavy tails, both require tail-calibrated safety margins, and both are amenable to GPD modeling of standardized residuals via the POT method.

### D. Safety Margins and Buffer Sizing

The problem of sizing safety buffers under uncertainty appears across engineering domains. In inventory management, the newsvendor model computes optimal order quantities based on demand-distribution quantiles [22]. In cloud computing, the dominant approach to safety-margin sizing remains the Gaussian assumption: provision at $\mu + k\sigma$ for some constant $k$, where $\mu$ and $\sigma$ are summary statistics of historical demand or forecast error [12].

The limitation of the Gaussian approach is well understood theoretically: for heavy-tailed distributions, a fixed Gaussian multiplier corresponds to a much lower effective quantile than it would under normality. This paper quantifies this gap empirically: across 14 model–dataset combinations, the EVT-calibrated buffer exceeds the Gaussian-equivalent buffer *at the same confidence level* by factors of 1.07× to 2.95× (Table VIII), providing direct evidence that the Gaussian assumption leads to materially under-sized buffers in the serverless provisioning context.

---

## III. BACKGROUND

### A. Extreme Value Theory and the Generalized Pareto Distribution

Let $Z_1, Z_2, \ldots, Z_n$ be independent and identically distributed random variables from a continuous distribution $F$. The Peaks-Over-Threshold (POT) method considers the conditional distribution of exceedances $Y = Z - u$ given $Z > u$, for a sufficiently high threshold $u$. The Pickands–Balkema–de Haan theorem [17], [18] states that, for a large class of parent distributions $F$, the conditional excess distribution converges to a Generalized Pareto Distribution (GPD) as $u$ increases:

$$F_u(y) = P(Z - u \leq y \mid Z > u) \approx G_{\xi,\beta}(y), \quad y \geq 0$$

where

$$G_{\xi,\beta}(y) = 1 - \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}, \quad \xi \neq 0$$

and $G_{0,\beta}(y) = 1 - e^{-y/\beta}$ when $\xi = 0$. The parameter $\xi \in \mathbb{R}$ is the *shape* (or *tail index*) parameter and $\beta > 0$ is the *scale* parameter. The shape parameter governs the tail behavior:

- $\xi > 0$: Heavy tail (Pareto-type). The larger $\xi$, the heavier the tail.
- $\xi = 0$: Exponential tail (light-tailed, equivalent to the Gaussian tail class).
- $\xi < 0$: Bounded upper tail (short-tailed, with finite right endpoint at $u - \beta/\xi$).

The support of the GPD is $y \geq 0$ when $\xi \geq 0$, and $0 \leq y \leq -\beta/\xi$ when $\xi < 0$.

### B. Value-at-Risk and Conditional Value-at-Risk

Given a loss distribution with CDF $F$ and a confidence level $\alpha \in (0,1)$, the *Value-at-Risk* at level $\alpha$ is the $\alpha$-quantile of the distribution:

$$\text{VaR}_\alpha = F^{-1}(\alpha) = \inf\{z : F(z) \geq \alpha\}$$

VaR answers the question: "What is the loss threshold such that the probability of exceeding it is at most $1-\alpha$?" However, VaR has two well-known deficiencies: it provides no information about the magnitude of losses beyond the threshold, and it is not sub-additive, meaning it can penalize diversification [19].

The *Conditional Value-at-Risk* (CVaR), also called *Expected Shortfall* (ES), resolves both deficiencies:

$$\text{CVaR}_\alpha = E[Z \mid Z > \text{VaR}_\alpha] = \frac{1}{1-\alpha}\int_\alpha^1 \text{VaR}_p \, dp$$

CVaR is the expected value of losses exceeding VaR — the average of the "worst $(1-\alpha)$ fraction" of outcomes. CVaR is coherent (sub-additive, positive-homogeneous, translation-invariant, monotone) and is therefore preferred over VaR in modern risk management [19], [20].

When the exceedances follow a GPD with parameters $(\xi, \beta)$ and the threshold exceedance probability is $\zeta_u = P(Z > u)$, the VaR and CVaR of the original distribution $Z$ can be expressed in closed form:

$$\text{VaR}_\alpha = u + \frac{\beta}{\xi}\left[\left(\frac{1-\alpha}{\zeta_u}\right)^{-\xi} - 1\right]$$

$$\text{CVaR}_\alpha = \frac{\text{VaR}_\alpha}{1 - \xi} + \frac{\beta - \xi \cdot u}{1 - \xi}, \quad \xi < 1$$

The condition $\xi < 1$ is necessary and sufficient for CVaR to be finite. In this work, all fitted GPD models satisfy $\xi < 1$ (Table III), with 95% bootstrap confidence intervals confirming this property (Table IX).

### C. The Gaussian Baseline at a Matched Confidence Level

To isolate the effect of tail *shape*, the EVT buffer must be compared against a Gaussian buffer evaluated at the *same* confidence level $\alpha$. The relevant Gaussian quantity is therefore the Gaussian CVaR (Expected Shortfall), not the Gaussian VaR. For a standard normal variable, the closed-form Expected Shortfall at level $\alpha$ is

$$K_{\text{Gaussian}} = \frac{\varphi\!\left(\Phi^{-1}(\alpha)\right)}{1 - \alpha},$$

where $\varphi$ is the standard normal probability density function and $\Phi^{-1}$ is the standard normal quantile function. At $\alpha = 0.99$, $\Phi^{-1}(0.99) \approx 2.326$ and $K_{\text{Gaussian}} = \varphi(2.326)/0.01 \approx 2.6652$. (For reference, the Gaussian VaR at the same level is only $\Phi^{-1}(0.99) \approx 2.326$; using VaR rather than CVaR would understate the Gaussian baseline and inflate the apparent EVT advantage. We deliberately use the stronger CVaR baseline.)

### D. Connection to the Provisioning Problem

In the serverless provisioning context, the random variable of interest is the standardized forecast residual $z_t = (d_t - \hat{d}_t) / \sigma$, where $d_t$ is the actual demand, $\hat{d}_t$ is the forecast, and $\sigma$ is the residual standard deviation. Positive values of $z_t$ correspond to under-predictions (demand exceeds the forecast), which produce cold starts if the provisioned buffer is insufficient.

The provisioning buffer is set to $\sigma_t \cdot \text{CVaR}_z(\alpha)$, where $\text{CVaR}_z(\alpha)$ is the CVaR of the standardized residual distribution at confidence level $\alpha$, and $\sigma_t$ is the time-varying local volatility. This formulation has a direct risk-management interpretation: the buffer is sized to cover the expected magnitude of an under-prediction given that the under-prediction exceeds the $\alpha$-quantile. At $\alpha = 0.99$, the buffer covers the average of the worst 1% of forecast errors.

The advantage of this approach over a Gaussian buffer ($\sigma_t \cdot K_{\text{Gaussian}}$) is that the EVT-derived $\text{CVaR}_z$ automatically adapts to the actual tail shape. If residuals are heavy-tailed ($\xi > 0$), $\text{CVaR}_z > K_{\text{Gaussian}}$ and the buffer is appropriately larger. If residuals are light-tailed ($\xi < 0$), $\text{CVaR}_z$ may be smaller, avoiding unnecessary over-provisioning. The GPD framework provides a data-driven answer to the question "how much heavier than Gaussian are these tails?" — a question that the Gaussian assumption simply ignores.

---

## IV. PROPOSED METHODOLOGY

### A. System Architecture

The system is implemented in Python 3.11 and comprises four principal modules, illustrated schematically in Fig. 1. **[IMAGE: none in project — architecture schematic to be drawn manually; no file in `graphs/`]**

**1) Data Pipeline.** Raw per-function invocation traces are aggregated into minute-level platform-wide demand series. Lag features $\text{lag}_k[t] = d[t-k]$ for $k \in \{1, 2, \ldots, 10\}$ and a seasonal lag $\text{lag}_{1440}[t] = d[t-1440]$ (same minute on the prior day) are computed. Data is split chronologically into training (60%), validation (20%), and test (20%) partitions with no shuffling. Fig. 2 shows the Azure demand time series with train/test split boundaries. **[IMAGE: graphs/preprocessing/azure/timeseries_plot.png]**

**2) Forecasting Models.** Six baseline models implement an abstract interface (`BaseModel`) with `fit(train_df)` and `predict(df)` methods. The `predict()` method is contractually restricted to lag columns only; the `concurrency` (demand) column is never accessed during inference, preventing data leakage.

**3) Provisioning Simulator.** A deterministic timestep-by-timestep simulator computes provisioned capacity as $p[t] = \lceil \hat{d}[t] \rceil$, cold starts as $\max(0,\, d[t] - p[t])$, idle capacity as $\max(0,\, p[t] - d[t])$, and cost as $C[t] = c_{\text{cold}} \cdot \text{cold}[t] + c_{\text{idle}} \cdot \text{idle}[t]$, where $c_{\text{cold}} = 10$ and $c_{\text{idle}} = 1$.

**4) Evaluation Framework.** Metrics include request SLA ($1 - \sum \text{cold} / \sum d$), extreme SLA (request SLA restricted to timesteps where $d[t]$ exceeds the training P99 threshold), total cost, and cold-start rate. Extreme events are defined as timesteps where demand exceeds $P_{99}$ of the training concurrency distribution. This threshold is computed exclusively from training data.

The libraries employed are NumPy 2.1.3, pandas 2.3.2, SciPy 1.15.2, scikit-learn 1.6.1, PyTorch 2.9.1, and Matplotlib 3.10.1.

### B. Algorithmic Implementation

#### 1) Forecasting Baselines

Six models span the complexity spectrum:

| Model | Prediction Rule | Parameters |
|-------|----------------|------------|
| Reactive | $\hat{d}[t] = \text{lag}_1[t]$ | 0 |
| Static P90 | $\hat{d}[t] = P_{90}(\text{train})$ | 1 |
| Forecast Only | $\hat{d}[t] = \frac{1}{10}\sum_{k=1}^{10}\text{lag}_k[t]$ | 0 |
| Seasonal Naive | $\hat{d}[t] = \text{lag}_{1440}[t]$ | 0 |
| Linear Seasonal | $\hat{d}[t] = w_0 + w_1 \cdot \text{lag}_1[t] + w_2 \cdot \text{lag}_{1440}[t]$ | 3 |
| TCN | Causal dilated 1D convolutions + seasonal scalar | 22,210 |

The Reactive model represents the simplest possible forecaster: the prediction for the next timestep is the most recently observed demand. The Static P90 model provisions at a constant level (the 90th percentile of training demand), representing a fixed over-provisioning strategy. The Forecast Only model averages the ten most recent observations, applying uniform smoothing. The Seasonal Naive model captures daily periodicity by using the demand from the same minute on the previous day [16]. The Linear Seasonal model combines reactive and seasonal components via ordinary least squares regression. These five models collectively represent the space of simple, interpretable forecasting strategies.

The TCN architecture consists of four residual blocks with channel widths [32, 32, 32, 32], kernel size $k=3$, and dilation factors $[1, 2, 4, 8]$. Each block contains two causal convolution layers with weight normalization, ReLU activation, and dropout ($p=0.2$). The receptive field is computed as:

$$R = 1 + 2(k-1)\sum_{i=0}^{L-1} 2^i = 1 + 2 \times 2 \times (1+2+4+8) = 61$$

This receptive field of 61 timesteps (61 minutes) covers the full 10-lag input window with substantial margin, enabling the network to learn multi-scale temporal dependencies. The seasonal feature $\text{lag}_{1440}$ is normalized and concatenated to the temporal block output before a final linear layer, providing explicit access to daily periodicity without relying solely on the convolutional receptive field. The network has 22,210 trainable parameters.

Training uses MSE loss on z-score-normalized targets, Adam optimizer (learning rate $10^{-3}$), ReduceLROnPlateau scheduler (patience 10, factor 0.5), and early stopping (patience 15, evaluated on the held-out validation set, with restoration of the best-validation checkpoint). All random seeds are fixed at 42 with deterministic PyTorch operations (`torch.backends.cudnn.deterministic = True`). Inference is performed on CPU.

#### 2) EVT-CVaR Risk-Aware Wrapper

The risk-aware model wraps any base forecaster and produces buffered predictions:

$$\hat{d}_{\text{risk}}[t] = \hat{d}_{\text{base}}[t] + \sigma_t \cdot \text{CVaR}_z$$

**Training Phase:**

*Step 1.* Compute training residuals: $\varepsilon_i = d_i - \hat{d}_{\text{base},i}$ for all training timesteps $i$.

*Step 2.* Compute global training volatility: $\sigma_{\text{train}} = \text{std}(\varepsilon)$.

*Step 3.* Standardize residuals: $z_i = \varepsilon_i / \sigma_{\text{train}}$.

*Step 4.* Apply the Peaks-Over-Threshold (POT) method. Select threshold $u = P_{\theta}(z)$ where $\theta$ is the threshold percentile (default: 90). Extract exceedances $x_j = z_j - u$ for all $z_j > u$.

*Step 5.* Fit a Generalized Pareto Distribution (GPD) to the exceedances via Maximum Likelihood Estimation:

$$F_{\text{GPD}}(x;\, \xi,\, \beta) = 1 - \left(1 + \frac{\xi x}{\beta}\right)^{-1/\xi}, \quad \xi \neq 0$$

where $\xi$ is the shape (tail index) parameter and $\beta > 0$ is the scale parameter.

*Step 6.* Compute Value-at-Risk at confidence level $\alpha$:

$$\text{VaR}(\alpha) = u + \frac{\beta}{\xi}\left[\left(\frac{1-\alpha}{P(z > u)}\right)^{-\xi} - 1\right]$$

*Step 7.* Compute Conditional Value-at-Risk (Expected Shortfall):

$$\text{CVaR}_z(\alpha) = \frac{\text{VaR}(\alpha)}{1 - \xi} + \frac{\beta - \xi \cdot u}{1 - \xi}, \quad \xi < 1$$

**Inference Phase (Sequential):**

At each test timestep $t > 0$:

1. Compute base prediction $\hat{d}_{\text{base}}[t]$ from lag columns.
2. Reconstruct the prior residual: $\varepsilon_{t-1} = \text{lag}_1[t] - \hat{d}_{\text{base}}[t-1]$.
3. Maintain a rolling window of residuals. If $|\text{history}| \geq W$, compute $\sigma_t = \text{std}(\text{last } W \text{ residuals}) + 10^{-8}$; otherwise $\sigma_t = \sigma_{\text{train}}$.
4. Compute buffer: $b[t] = \sigma_t \cdot \text{CVaR}_z$.
5. Final prediction: $\hat{d}_{\text{risk}}[t] = \hat{d}_{\text{base}}[t] + b[t]$.

The default anchor parameters are $\alpha = 0.99$, $W = 30$, $\theta = P_{90}$.

The wrapper is applied to five of the six baselines. Static P90 is excluded because it emits a constant prediction: its residual series carries no forecast structure for the rolling-volatility estimator to track, so the dynamic buffer is undefined in a meaningful sense. The remaining five forecasters all produce time-varying predictions and are wrapped without modification.

**Leakage Prevention.** A critical design constraint is that the inference loop never reads the `concurrency` column of the evaluation data. Past actual demand is reconstructed exclusively through $\text{lag}_1[t]$, which equals $d[t-1]$ and is strictly historical information available at time $t$. The provisioning simulator enforces this constraint: the `predict()` method receives a dataframe from which the `concurrency` column has been removed. This design ensures that the evaluation is realistic — in production, the platform knows past demand but not future demand, exactly as modeled. We emphasize that the rolling estimate $\sigma_t$ uses only residuals from times $0, \ldots, t-1$; it is an online estimator and introduces no lookahead.

### C. Data Processing

#### 1) Azure Functions 2019

The Azure Functions 2019 dataset [2] comprises 14 daily files of per-function invocation counts at 1-minute resolution. Processing aggregates all functions per minute, producing 20,160 rows ($14 \times 1440$). Timestamps are validated for monotonic ordering, uniqueness, and uniform 60-second spacing. The demand distribution is shown in Fig. 3, exhibiting substantial right-skewness characteristic of cloud workloads. **[IMAGE: graphs/preprocessing/azure/histogram_plot.png]** We note that the aggregated series counts invocations per minute and is used as a provisioning demand proxy; the limitations of this proxy are discussed in Section VII-E.

After lag feature construction and burn-in (dropping the first 1,440 rows for $\text{lag}_{1440}$), the resulting 18,720 rows are split into train (11,232), validation (3,744), and test (3,744). This chronological split ensures that no future information leaks into training.

#### 2) Huawei Cloud

The Huawei Cloud dataset comprises five function regions (R1–R5) plus a combined aggregate equal to their elementwise sum, each spanning 31 days at 1-minute resolution. After identical feature engineering and burn-in, each configuration yields 43,200 usable rows, split into train (25,920), validation (8,640), and test (8,640). The regional decomposition is shown in Fig. 4, illustrating substantial heterogeneity across regions. **[IMAGE: graphs/preprocessing/huawei/region_decomposition.png]**

#### 3) Validation

Automated checks verify: (a) lag correctness ($\text{lag}_k[t] = d[t-k]$ exactly), (b) absence of NaN values in all splits, (c) strict chronological ordering with no train/val/test overlap, (d) row-count conservation across splits, and (e) the additive invariant that the Huawei combined series equals the exact elementwise sum of R1–R5 at every timestep.

---

## V. EXPERIMENTAL SETUP

### A. Experimental Environment

All experiments were executed under Python 3.11.6 with pinned dependencies (SciPy 1.15.2 for GPD MLE reproducibility, PyTorch 2.9.1 CPU build with seed=42 and `cudnn.deterministic=True`). The provisioning cost model uses $c_{\text{cold}} = 10$ and $c_{\text{idle}} = 1$, reflecting the principle that cold starts incur approximately an order of magnitude greater operational impact than idle capacity [4]. This ratio is an experimental assumption and is not derived from any specific cloud provider's pricing schedule. The sensitivity of all results to this ratio is explicitly evaluated in Section VI-F.3.

### B. Evaluation Metrics

Four primary metrics are computed by the provisioning simulator:

1. **Request SLA**: $\text{SLA}_{\text{req}} = 1 - \sum_t \text{cold}[t] / \sum_t d[t]$. The fraction of total demand served without cold starts.
2. **Extreme SLA**: $1 - \sum_{t \in E} \text{cold}[t] / \sum_{t \in E} d[t]$, where $E$ is the set of timesteps with $d[t] > P_{99}(\text{train})$. This demand-weighted metric isolates provisioning performance during demand spikes.
3. **Total Cost**: $C = \sum_t (c_{\text{cold}} \cdot \text{cold}[t] + c_{\text{idle}} \cdot \text{idle}[t])$. The weighted sum of cold-start and idle-capacity costs.
4. **Cold-Start Rate**: The fraction of timesteps with any cold starts ($\text{cold}[t] > 0$).

### C. Extreme Event Threshold

Extreme events are defined as timesteps where demand exceeds $P_{99}$ of the *training* concurrency distribution. The threshold is computed exclusively from training data to prevent test-set leakage. For Azure, the threshold is $P_{99}(\text{train}) = 785{,}458$ invocations/minute, yielding 26 extreme timesteps in the 3,744-timestep test set. For Huawei Combined, the threshold is 729 invocations/minute, yielding 151 extreme timesteps in the 8,640-timestep test set.

### D. Experimental Phases

The experimental pipeline comprises five phases:

- **Phase 1**: Evaluate all six baseline models on the Azure test set.
- **Phase 2**: Wrap each eligible baseline with the EVT-CVaR risk-aware layer and evaluate on Azure.
- **Phase 3**: Sensitivity analysis over 30 hyperparameter configurations for Reactive and TCN on Azure.
- **Phase 4**: 2×2 factorial ablation (EVT vs. Gaussian multiplier × static vs. dynamic volatility) on Azure.
- **Phase 5**: Replicate Phases 1–2 on the Huawei Cloud dataset with zero methodological modification.

Each phase is accompanied by an automated audit that verifies leakage-freeness, the accounting identity ($\text{cold}$ and $\text{idle}$ mutually exclusive and non-negative), test-set identity across models, and parameter sanity. All audits pass. Two checks in the Phase 2 audit are recorded as *expected failures* (Section VI-B) and documented rather than suppressed.

---

## VI. RESULTS

### A. Phase 1: Forecasting Baselines (Azure)

TABLE I: PHASE 1 BASELINE RESULTS (AZURE TEST SET, 3,744 TIMESTEPS)

| Model | Request SLA | Extreme SLA | Total Cost | Cold Starts | Cold Start Rate |
|-------|------------|------------|-----------|-------------|-----------------|
| Reactive | 0.9848 | 0.9491 | 407,765,210 | 37,072,085 | 0.4527 |
| Static P90 | 0.9925 | 0.8650 | 370,907,591 | 18,318,487 | 0.1514 |
| Forecast Only | 0.9823 | 0.8966 | 475,762,660 | 43,258,850 | 0.4308 |
| Seasonal Naive | 0.9502 | 0.9012 | 1,262,838,389 | 121,420,546 | 0.6322 |
| Linear Seasonal | 0.9815 | 0.9383 | 478,079,673 | 45,160,587 | 0.5537 |
| **TCN** | **0.9859** | **0.9436** | **371,364,913** | **34,377,188** | **0.4971** |

The TCN achieves the lowest total cost (371.4M) among the forecasting models while maintaining the highest request SLA among the non-constant forecasters (0.9859). Static P90 achieves a higher request SLA (0.9925) but exhibits the worst extreme SLA (0.8650): its constant prediction fails to track demand spikes, so during extreme events its fixed provisioning level falls far below actual demand. This illustrates the fundamental limitation of static provisioning: strong average-case performance at the expense of catastrophic tail-case performance, and it is precisely why Static P90 is unsuitable as a base forecaster for the risk-aware wrapper. Total test-set demand is 2,437,408,182 requests across 3,744 timesteps.

The prediction error distributions for all six baselines are shown in Fig. 5. All models exhibit right-skewed residual distributions with heavy tails, foreshadowing the EVT analysis in Phase 2. **[IMAGE: graphs/phase1/azure/prediction_error_distribution.png]**

### B. Phase 2: Risk-Aware EVT-CVaR Provisioning (Azure)

TABLE II: PHASE 2 RISK-AWARE RESULTS (AZURE TEST SET)

| Model | Request SLA | Extreme SLA | Total Cost | Cold Starts | Cold Start Reduction |
|-------|------------|------------|-----------|-------------|---------------------|
| RiskAware(Reactive) | 0.9996 | 0.9969 | 446,556,913 | 865,343 | −97.7% |
| RiskAware(Forecast Only) | 0.9996 | 0.9931 | 489,028,151 | 1,085,265 | −97.5% |
| RiskAware(Seasonal Naive) | 0.9943 | 0.9790 | 410,938,105 | 13,851,671 | −88.6% |
| RiskAware(Linear Seasonal) | 0.9997 | 0.9951 | 365,575,619 | 823,624 | −98.2% |
| **RiskAware(TCN)** | **0.9997** | **0.9944** | **342,367,156** | **741,901** | **−97.8%** |

RiskAware(TCN) achieves simultaneous improvement on all three primary metrics relative to its Phase 1 baseline: request SLA increases from 0.9859 to 0.9997 (+1.38 percentage points), extreme SLA increases from 0.9436 to 0.9944 (+5.08 pp), and total cost decreases from 371.4M to 342.4M (−7.8%). Cold starts decrease from 34,377,188 to 741,901 (−97.8%). Across the five wrapped models, request SLA reaches 0.994–0.9997 and extreme SLA reaches 0.979–0.997.

The dynamic buffer behavior is illustrated in Fig. 6, which shows the time-varying buffer $b[t] = \sigma_t \cdot \text{CVaR}_z$ for RiskAware(TCN). **[IMAGE: graphs/phase2/azure/dynamic_buffer.png]** The buffer adapts to local forecast uncertainty: during volatile periods, $\sigma_t$ increases and the buffer widens; during stable periods, the buffer contracts, conserving resources. The SLA comparison across all models before and after the EVT-CVaR wrapper is shown in Fig. 7. **[IMAGE: graphs/phase2/azure/sla_comparison.png]**

The Phase 2 audit records two *expected failures* on the diagnostic check $\text{mean}(b \mid \text{extreme}) > \text{mean}(b \mid \text{normal})$, for RiskAware(Forecast_Only) and RiskAware(Seasonal_Naive). These two base models partially predict demand spikes through their smoothing/seasonal components, so their residuals during spikes are *smaller* than average; consequently $\sigma_t$ — and therefore the buffer — does not enlarge during extremes for these specific models. This is documented, expected behavior, not a system error: it reflects the residual structure of the base model, and these models still reduce cold starts by 88.6% and 97.5% respectively. The buffer's full risk-responsiveness is realized for models that are genuinely surprised by spikes (Reactive, TCN), which motivates TCN as the preferred base model.

TABLE III: EVT PARAMETERS (AZURE, $\alpha = 0.99$, THRESHOLD = $P_{90}$)

| Model | $\xi$ | $\beta$ | VaR | CVaR$_z$ | $K_{\text{Gaussian}}$ | Ratio |
|-------|------|--------|-----|---------|---------------------|-------|
| RiskAware(Reactive) | −0.0928 | 1.1121 | 3.3388 | 4.1605 | 2.6652 | 1.56× |
| RiskAware(Forecast Only) | 0.0026 | 0.9377 | 3.3324 | 4.2782 | 2.6652 | 1.61× |
| RiskAware(Seasonal Naive) | 0.1845 | 0.5200 | 2.5684 | 3.5435 | 2.6652 | 1.33× |
| RiskAware(Linear Seasonal) | 0.0192 | 0.8942 | 3.2076 | 4.1606 | 2.6652 | 1.56× |
| RiskAware(TCN) | 0.0222 | 0.9265 | 3.2977 | 4.2949 | 2.6652 | 1.61× |

All GPD shape parameters satisfy $\xi < 1$, ensuring finite CVaR. The EVT-derived $\text{CVaR}_z$ exceeds the Gaussian-equivalent buffer multiplier $K_{\text{Gaussian}} = \varphi(\Phi^{-1}(\alpha))/(1-\alpha) \approx 2.665$ at $\alpha = 0.99$ (Section III-C) by factors of 1.33× to 1.61× on Azure, quantifying the degree to which the Gaussian assumption would under-buffer at the same confidence level.

### C. Phase 3: Sensitivity Analysis

Thirty hyperparameter configurations were evaluated, comprising one-at-a-time sweeps ($\alpha \in \{0.95, 0.975, 0.99\}$; $W \in \{10, 30, 60\}$; threshold $\in \{P_{85}, P_{90}, P_{95}\}$) and 8 full-factorial boundary configurations, deduplicated to 15 unique configurations across two base models. The sensitivity surface is visualized in Fig. 8. **[IMAGE: graphs/phase3/azure/sensitivity_curves.png]**

TABLE IV: SENSITIVITY ANALYSIS — SELECTED CONFIGURATIONS (AZURE, TCN)

| $\alpha$ | $W$ | Threshold | Request SLA | Total Cost |
|---------|-----|-----------|------------|-----------|
| 0.95 | 30 | P90 | 0.9989 | 238,877,676 |
| 0.975 | 30 | P90 | 0.9993 | 280,305,253 |
| 0.99 | 30 | P90 | 0.9997 | 342,367,156 |
| 0.99 | 10 | P90 | 0.9993 | 321,190,643 |
| 0.99 | 60 | P90 | 0.9999 | 346,401,934 |
| 0.99 | 30 | P85 | 0.9997 | 350,419,070 |
| 0.99 | 30 | P95 | 0.9997 | 340,880,633 |

All 30 configurations maintain request SLA $\in [0.9978,\, 0.99995]$, confirming that the method exceeds the 0.99 baseline across the full parameter space. The confidence level $\alpha$ is the primary cost–SLA lever: reducing $\alpha$ from 0.99 to 0.95 decreases cost by 30% (342M → 239M for TCN) at a cost of 0.08 pp in request SLA. The volatility window $W$ and POT threshold percentile exhibit near-inert effects on both SLA and cost, as shown in the interaction plots (Fig. 9). **[IMAGE: graphs/phase3/azure/interaction_plots.png]**

### D. Phase 4: Ablation Study

A 2×2 factorial design decomposes the Phase 2 buffer into two independent factors: (A) multiplier type (Gaussian $K_{\text{Gaussian}} = 2.665$ vs. EVT $\text{CVaR}_z$) and (B) volatility type (static $\sigma_{\text{train}}$ vs. dynamic rolling $\sigma_t$). The full ablation heatmap is shown in Fig. 10. **[IMAGE: graphs/phase4/azure/ablation_2x2_heatmap.png]**

TABLE V: ABLATION RESULTS — 2×2 FACTORIAL, REQUEST SLA AND COST (AZURE)

| Condition | $\sigma$ Type | Multiplier | Reactive SLA | Reactive Cost | TCN SLA | TCN Cost |
|-----------|-------------|-----------|-------------|--------------|---------|---------|
| C0 | None | None | 0.9848 | 407,765,210 | 0.9859 | 371,364,913 |
| C1 | Static | Gaussian | 0.9992 | 323,940,760 | 0.9992 | 239,130,863 |
| C2 | Dynamic | Gaussian | 0.9987 | 314,772,764 | 0.9988 | 235,816,829 |
| C3 | Static | EVT | 0.9999 | 472,617,158 | 0.9999 | 358,280,510 |
| C4 | Dynamic | EVT | 0.9996 | 446,556,913 | 0.9997 | 342,367,156 |

TABLE VI: ABLATION — EXTREME SLA (AZURE)

| Condition | Reactive Extreme SLA | TCN Extreme SLA |
|-----------|---------------------|----------------|
| C0 (No Buffer) | 0.9491 | 0.9436 |
| C1 (Static+Gaussian) | 0.9934 | 0.9865 |
| C2 (Dynamic+Gaussian) | 0.9893 | 0.9833 |
| C3 (Static+EVT) | 0.9999 | 0.9977 |
| C4 (Dynamic+EVT) | 0.9969 | 0.9944 |

The transition C0→C1 (+1.33 to +1.44 pp request SLA) constitutes the dominant effect, indicating that adding any calibrated buffer closes approximately 94% of cold starts. The EVT multiplier (C1→C3 and C2→C4) provides additional tail protection: across the Gaussian conditions (C1, C2) extreme SLA ranges 0.983–0.993, whereas across the EVT conditions (C3, C4) it ranges 0.994–0.9999. Dynamic volatility (C3→C4 and C1→C2) functions as a cost optimizer, reducing cost by 4–6% at a negligible request-SLA decrease of 0.02–0.03 pp. The highest extreme SLA is therefore obtained by the static-EVT corner (C3), while the dynamic-EVT corner (C4, the full Phase 2 model) trades a small amount of SLA for lower cost. The per-component incremental contributions to SLA and cost are decomposed in Fig. 11. **[IMAGE: graphs/phase4/azure/ablation_incremental.png]**

### E. Phase 5: Cross-Dataset Generalization (Huawei)

The Azure methodology was applied to the Huawei Cloud dataset with zero modification to $\alpha$, $W$, threshold, cost function, feature set, or model architecture.

TABLE VII: PHASE 2 RESULTS (HUAWEI COMBINED, 8,640 TIMESTEPS)

| Model | Request SLA | Extreme SLA | Cold Starts | Cold Start Reduction |
|-------|------------|------------|-------------|---------------------|
| RiskAware(Reactive) | 0.9973 | 0.9554 | 6,634 | −98.7% |
| RiskAware(Forecast Only) | 0.9968 | 0.9466 | 7,868 | −97.9% |
| RiskAware(Seasonal Naive) | 0.9959 | 0.9376 | 10,267 | −96.2% |
| RiskAware(Linear Seasonal) | 0.9960 | 0.9365 | 10,070 | −96.5% |
| RiskAware(TCN) | 0.9959 | 0.9339 | 10,189 | −95.5% |

Cold-start reductions of 95–99% are achieved across all five wrapped models, consistent with the Azure results, and request SLA exceeds 0.99 for every model. Total test-set demand on Huawei Combined is 2,495,264 requests across 8,640 timesteps. The cross-dataset cold-start reduction is summarized in Fig. 12. **[IMAGE: graphs/phase5/cold_start_reduction.png]**

### F. Cross-Dataset Tail Analysis

#### 1) EVT-Gaussian Gap Across Datasets

TABLE VIII: EVT-TO-GAUSSIAN RATIO ($\text{CVaR}_z / K_{\text{Gaussian}}$) ACROSS DATASETS

| Dataset | Reactive $\xi$ | TCN $\xi$ | Reactive Ratio | TCN Ratio |
|---------|---------------|----------|---------------|----------|
| Azure | −0.0928 | 0.0222 | 1.56× | 1.61× |
| Huawei Combined | −0.0723 | 0.2780 | 1.43× | 2.05× |
| Huawei R1 | 0.0026 | 0.3580 | 1.29× | 2.30× |
| Huawei R2 | 0.4107 | 0.5013 | 1.98× | 2.47× |
| Huawei R3 | −0.2095 | 0.1538 | 1.16× | 1.63× |
| Huawei R4 | −0.1736 | 0.5446 | 1.73× | 2.95× |
| Huawei R5 | −0.2288 | 0.0148 | 1.07× | 1.35× |

The EVT-to-Gaussian ratio exceeds 1.0 in all 14 model–dataset combinations (median 1.62×), as visualized in the tail-heaviness comparison (Fig. 13). **[IMAGE: graphs/phase5/tail_heaviness_comparison.png]** The per-dataset ratios $\text{CVaR}_z / K_{\text{Gaussian}}$ are compared directly in Fig. 14. **[IMAGE: graphs/phase5/evt_multiplier_comparison.png]** This confirms that heavy-tailed behavior generalizes across cloud providers. TCN residuals exhibit systematically heavier tails than Reactive residuals ($\xi_{\text{TCN}} > \xi_{\text{Reactive}}$ in all seven datasets), indicating that the more complex model produces a residual distribution with greater tail mass.

Huawei extreme SLA values (0.934–0.955) are lower than Azure values (0.979–0.997). This is attributable to out-of-distribution demand spikes in the Huawei test set reaching approximately 5× the training $P_{99}$ threshold, compared to 1.10× on Azure. These extreme events exceed the calibrated buffer capacity.

#### 2) Bootstrap Confidence Intervals for EVT Parameters

TABLE IX: 95% PARAMETRIC BOOTSTRAP CONFIDENCE INTERVALS (AZURE)

| Model | $\hat{\xi}$ | $\xi$ 95% CI | $\widehat{\text{CVaR}}_z$ | CVaR$_z$ 95% CI |
|-------|-----------|-------------|------------------------|----------------|
| RiskAware(Reactive) | −0.0928 | [−0.151, −0.043] | 4.160 | [3.966, 4.351] |
| RiskAware(TCN) | 0.0222 | [−0.040, 0.080] | 4.295 | [4.047, 4.541] |
| RiskAware(Linear Seasonal) | 0.0192 | [−0.044, 0.076] | 4.161 | [3.926, 4.404] |

All bootstrap confidence intervals for $\text{CVaR}_z$ lie entirely above $K_{\text{Gaussian}} = 2.665$, confirming that the EVT-to-Gaussian gap is statistically significant at the 95% level. Zero resamples produced infinite CVaR values, verifying that $\xi < 1$ holds with high probability.

#### 3) Cost-Ratio Sensitivity

TABLE X: TOTAL COST UNDER ALTERNATIVE COST RATIOS (AZURE, TCN)

| Condition | $c_{\text{cold}}:c_{\text{idle}}$ = 5:1 | 10:1 | 20:1 |
|-----------|--------------------------------------|------|------|
| Phase 1 TCN (C0) | 199,478,973 | 371,364,913 | 715,136,793 |
| RiskAware(TCN) (C4) | 338,657,651 | 342,367,156 | 349,786,166 |

Under the default 10:1 ratio, RiskAware(TCN) saves 29M (7.8%). Under a 20:1 ratio, the savings increase to 365M (51%), as the cold-start penalty dominates and the 97.8% cold-start reduction becomes decisive. Under a 5:1 ratio, the unbuffered TCN is more cost-efficient because its lower idle capacity is less penalized. The break-even ratio thus lies between 5:1 and 10:1, and the qualitative conclusions hold across the tested range.

---

## VII. DISCUSSION

### A. Interpretation of Results

The results across five experimental phases converge on a consistent finding: dynamic EVT-CVaR provisioning is a robust, model-agnostic method for reducing serverless cold starts by one to two orders of magnitude. Three aspects merit extended discussion.

**The dominance of buffer introduction over buffer refinement.** The ablation study (Tables V–VI) reveals that the transition from no buffer (C0) to a static Gaussian buffer (C1) accounts for approximately 94% of the total cold-start reduction. This suggests that the *existence* of a calibrated safety margin is far more important than its precise calibration. However, the remaining improvement — contributed by EVT tail calibration — is concentrated in extreme SLA, where it moves performance from 0.983–0.993 (Gaussian conditions) to 0.994–0.9999 (EVT conditions). For operators whose SLA contracts specify penalties for extreme-event failures, this tail improvement may be disproportionately valuable despite its modest magnitude in aggregate terms.

**The cost-reducing effect of risk-aware provisioning.** A counterintuitive result is that RiskAware(TCN) achieves *lower* total cost (342.4M) than the unbuffered TCN (371.4M), despite provisioning more aggressively. This occurs because the cost function assigns a 10:1 penalty ratio to cold starts versus idle capacity. By spending roughly 307M more on idle capacity (28M → 335M), the wrapper eliminates roughly 336M in cold-start penalties (344M → 7.4M), yielding a net cost reduction of 29M. This dynamic is amplified under higher cost ratios: at 20:1, the savings reach 365M (51%). The cost-ratio sensitivity analysis (Table X) demonstrates that the break-even cost ratio — below which the unbuffered TCN is cheaper — lies between 5:1 and 10:1.

**TCN residuals are heavier-tailed than simple-model residuals.** Across all seven datasets (Table VIII), $\xi_{\text{TCN}} > \xi_{\text{Reactive}}$, meaning that the more complex forecaster produces residuals with heavier tails. This is consistent with the observation that the TCN captures more of the predictable structure in the demand series, leaving residuals dominated by the truly unpredictable component — which is disproportionately influenced by rare, extreme events. From a provisioning perspective, this implies that improved forecasting accuracy does not reduce the need for tail-aware buffering; if anything, it increases it.

### B. Comparison with Gaussian Buffering

The core empirical claim of this paper is that Gaussian-based safety margins are insufficient for serverless provisioning because forecast-error tails are heavier than Gaussian. We compare against the Gaussian buffer at a *matched* confidence level (Section III-C), so the gap below reflects tail shape rather than confidence target. The evidence is threefold:

1. **Parameter level:** The GPD shape parameter $\xi$ is positive in 9 of the 14 model–dataset combinations (Table VIII), indicating Pareto-type heavy tails. In the five cases where $\xi < 0$ (all involving the Reactive model), $\text{CVaR}_z$ still exceeds $K_{\text{Gaussian}}$ because the scale parameter $\beta$ compensates.

2. **Multiplier level:** The ratio $\text{CVaR}_z / K_{\text{Gaussian}}$ exceeds 1.0 in all 14 combinations, ranging from 1.07× (Reactive on Huawei R5) to 2.95× (TCN on Huawei R4), with a median of 1.62×.

3. **Confidence-interval level:** Bootstrap 95% confidence intervals for $\text{CVaR}_z$ (Table IX) lie entirely above $K_{\text{Gaussian}} = 2.665$ for all tested models, confirming that the gap is not an artifact of sampling variability.

The practical consequence is that a Gaussian buffer sized at $\sigma_t \cdot K_{\text{Gaussian}}$ achieves extreme SLA of 0.983–0.993 (ablation conditions C1–C2), whereas the EVT buffer achieves 0.994–0.9999 (conditions C3–C4). For operators targeting extreme SLA above 0.995, the Gaussian approach is insufficient.

### C. Cross-Provider Generalization

The Huawei results (Table VII) demonstrate that the methodology generalizes across cloud providers without modification. Cold-start reductions of 95–99% are achieved on a dataset with substantially different characteristics: different scale, different regional structure, and different temporal patterns.

However, the Huawei extreme SLA values (0.934–0.955) are notably lower than Azure values (0.979–0.997). This gap is attributable to the severity of out-of-distribution demand spikes: Huawei test-set peaks reach approximately 5× the training $P_{99}$ threshold, whereas Azure test-set peaks reach only 1.10× the training $P_{99}$. A training-calibrated buffer cannot fully absorb spikes that are five times larger than any spike observed during calibration. This limitation is inherent to any training-based approach and suggests that operational deployment should incorporate mechanisms for online recalibration when demand distributions shift substantially.

### D. Sensitivity and Robustness

The sensitivity analysis (Table IV, Fig. 8 — graphs/phase3/azure/sensitivity_curves.png) reveals that the method is robust to hyperparameter selection: all 30 configurations maintain request SLA above 0.9978. The confidence level $\alpha$ is the sole practically significant hyperparameter, functioning as a direct cost–SLA lever. The volatility window $W$ and POT threshold percentile $\theta$ have near-zero effect on provisioning outcomes, simplifying deployment: practitioners can fix $W = 30$ and $\theta = P_{90}$ and adjust only $\alpha$ to meet their SLA target.

### E. Limitations

Several limitations of this work should be acknowledged:

1. **Cost model.** The provisioning cost function ($c_{\text{cold}} = 10$, $c_{\text{idle}} = 1$) is an experimental assumption that does not correspond to any specific cloud provider's pricing structure. The cost-ratio sensitivity analysis (Table X) partially addresses this by evaluating outcomes under 5:1, 10:1, and 20:1 ratios, but actual production cost structures may involve non-linear terms (e.g., tiered pricing, reserved-instance discounts) that the linear model does not capture.

2. **Demand granularity.** Both datasets measure invocations per minute as a platform-wide (Azure) or per-region (Huawei) demand proxy. Neither captures per-request execution duration, which determines the actual number of simultaneously required container instances. True per-request concurrency would require function-duration data that is unavailable in the public traces.

3. **Stationarity assumption.** The EVT parameters ($\xi$, $\beta$) and the $\text{CVaR}_z$ multiplier are estimated once from training data and held fixed during inference. If the forecast-error distribution changes substantially between training and deployment — as evidenced by the Huawei OOD spikes — the calibrated buffer may be insufficient. Online recalibration of EVT parameters is a natural extension not implemented here.

4. **Single-step forecasting.** All models produce one-step-ahead forecasts. Multi-step horizons would enable proactive warm-up of instances before demand materializes, but would require different model architectures and evaluation protocols.

5. **Stochastic training.** The TCN results are reported for a single fixed seed (42) to ensure exact reproducibility. While the deterministic baselines are seed-invariant, the deep-learning results carry seed variance that is not quantified here; reporting multi-seed statistics is a straightforward extension.

---

## VIII. CONCLUSION

This paper demonstrates that dynamic EVT-CVaR provisioning is an effective, model-agnostic approach to serverless cold-start minimization. The following outcomes are verified by the stored experimental results:

1. **Cold-start reduction.** The RiskAware wrapper reduces cold starts by 88–98% across all five wrapped base models on Azure. The best configuration, RiskAware(TCN), reduces cold starts from 34,377,188 to 741,901 (−97.8%) while simultaneously decreasing total cost by 7.8%.

2. **Heavy-tail confirmation.** In all 14 model–dataset combinations across two cloud providers, the EVT-derived $\text{CVaR}_z$ exceeds the Gaussian equivalent $K_{\text{Gaussian}}$ at the same confidence level, with ratios from 1.07× to 2.95× (median 1.62×). Bootstrap 95% confidence intervals confirm the gap is statistically significant.

3. **Ablation decomposition.** The dominant effect (≈94% of the improvement) is the addition of any calibrated buffer (C0→C1). EVT tail calibration provides further improvement concentrated in extreme SLA (from 0.983–0.993 to 0.994–0.9999). Dynamic volatility functions as a cost optimizer (4–6% savings).

4. **Robustness.** All 30 sensitivity configurations maintain request SLA above 0.99. The confidence level $\alpha$ is the sole impactful hyperparameter.

5. **Generalization.** The frozen Azure methodology achieves 95–99% cold-start reduction on Huawei Cloud data across seven dataset configurations with zero modification.

**Future work.** Natural extensions include online recalibration of EVT parameters under distribution shift; multi-step forecasting horizons that enable proactive warm-up before demand materializes; per-function provisioning that incorporates execution durations to model true concurrency; multi-seed and additional-provider evaluation to strengthen external validity; and integration with platform keep-alive policies so that the risk-aware buffer and container-retention decisions are jointly optimized.

---

## REFERENCES

[1] E. Jonas, J. Schleier-Smith, V. Sreekanti, C.-C. Tsai, A. Khandelwal, Q. Pu, V. Shankar, J. Carreira, K. Krauth, N. Yadwadkar, J. E. Gonzalez, R. A. Popa, I. Stoica, and D. A. Patterson, "Cloud programming simplified: A Berkeley view on serverless computing," *arXiv preprint arXiv:1902.03383*, 2019.

[2] M. Shahrad, R. Fonseca, I. Goiri, G. Chaudhry, P. Batum, J. Cooke, E. Laureano, C. Tresness, M. Russinovich, and R. Bianchini, "Serverless in the wild: Characterizing and optimizing the serverless workload at a large cloud provider," in *Proc. USENIX Annu. Tech. Conf. (ATC)*, 2020, pp. 205–218.

[3] A. Agache, M. Brooker, A. Iordache, A. Liguori, R. Neugebauer, P. Piwonka, and D.-M. Popa, "Firecracker: Lightweight virtualization for serverless applications," in *Proc. USENIX Symp. Networked Syst. Design Implement. (NSDI)*, 2020, pp. 419–434.

[4] I. E. Akkus, R. Chen, I. Rimac, M. Stein, K. Satzke, A. Beck, P. Aditya, and V. Hilt, "SAND: Towards high-performance serverless computing," in *Proc. USENIX Annu. Tech. Conf. (ATC)*, 2018, pp. 923–935.

[5] J. Dean and L. A. Barroso, "The tail at scale," *Commun. ACM*, vol. 56, no. 2, pp. 74–80, Feb. 2013.

[6] W. E. Leland, M. S. Taqqu, W. Willinger, and D. V. Wilson, "On the self-similar nature of Ethernet traffic (extended version)," *IEEE/ACM Trans. Netw.*, vol. 2, no. 1, pp. 1–15, Feb. 1994.

[7] C. Reiss, A. Tumanov, G. R. Ganger, R. H. Katz, and M. A. Kozuch, "Heterogeneity and dynamicity of clouds at scale: Google trace analysis," in *Proc. ACM Symp. Cloud Comput. (SoCC)*, 2012, pp. 1–13.

[8] P. Embrechts, C. Klüppelberg, and T. Mikosch, *Modelling Extremal Events for Insurance and Finance*. Berlin, Germany: Springer-Verlag, 1997.

[9] J. Cadden, T. Unger, Y. Awad, H. Dong, O. Krieger, and J. Appavoo, "SEUSS: Skip redundant paths to make serverless fast," in *Proc. EuroSys*, 2020, pp. 1–15.

[10] T. Würthinger, C. Wimmer, A. Wöß, L. Stadler, G. Duboscq, C. Humer, G. Richards, D. Simon, and M. Wolczko, "One VM to rule them all," in *Proc. ACM Int. Symp. New Ideas, New Paradigms, Reflections Program. Softw. (Onward!)*, 2013, pp. 187–204.

[11] S. Bai, J. Z. Kolter, and V. Koltun, "An empirical evaluation of generic convolutional and recurrent networks for sequence modeling," *arXiv preprint arXiv:1803.01271*, 2018.

[12] T. Lorido-Botran, J. Miguel-Alonso, and J. A. Lozano, "A review of auto-scaling techniques for elastic applications in cloud environments," *J. Grid Comput.*, vol. 12, no. 4, pp. 559–592, Dec. 2014.

[13] Z. Gong, X. Gu, and J. Wilkes, "PRESS: PRedictive elastic resource scaling for cloud systems," in *Proc. IEEE Int. Conf. Netw. Service Manag. (CNSM)*, 2010, pp. 9–16.

[14] N. Roy, A. Dubey, and A. Gokhale, "Efficient autoscaling in the cloud using predictive models for workload forecasting," in *Proc. IEEE Int. Conf. Cloud Comput. (CLOUD)*, 2011, pp. 500–507.

[15] R. J. Hyndman, A. B. Koehler, R. D. Snyder, and S. Grose, "A state space framework for automatic forecasting using exponential smoothing methods," *Int. J. Forecast.*, vol. 18, no. 3, pp. 439–454, 2002.

[16] R. J. Hyndman and G. Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. Melbourne, Australia: OTexts, 2021.

[17] J. Pickands III, "Statistical inference using extreme order statistics," *Ann. Statist.*, vol. 3, no. 1, pp. 119–131, Jan. 1975.

[18] A. A. Balkema and L. de Haan, "Residual life time at great age," *Ann. Probab.*, vol. 2, no. 5, pp. 792–804, Oct. 1974.

[19] R. T. Rockafellar and S. Uryasev, "Optimization of conditional value-at-risk," *J. Risk*, vol. 2, no. 3, pp. 21–41, 2000.

[20] C. Acerbi and D. Tasche, "On the coherence of expected shortfall," *J. Banking Finance*, vol. 26, no. 7, pp. 1487–1503, Jul. 2002.

[21] A. J. McNeil and R. Frey, "Estimation of tail-related risk measures for heteroscedastic financial time series: An extreme value approach," *J. Empirical Finance*, vol. 7, no. 3–4, pp. 271–300, Nov. 2000.

[22] G. Perakis and G. Roels, "Regret in the newsvendor model with partial information," *Oper. Res.*, vol. 56, no. 1, pp. 188–203, Jan. 2008.

[23] A. Suresh and A. Gandhi, "ServerMore: Opportunistic execution of serverless functions in the cloud," in *Proc. ACM Symp. Cloud Comput. (SoCC)*, 2021, pp. 570–584.

---

## FIGURE CAPTIONS

**Fig. 1.** System architecture of the proposed dynamic risk-aware provisioning framework, organized into four stages: (0) the data pipeline; (1) a model-agnostic base forecaster; (2) offline EVT-CVaR calibration on training residuals; and (3) online, sequential risk-aware inference, followed by the provisioning simulator and evaluation. Solid arrows denote training-time/offline data and the frozen calibrated parameters ($\sigma_{\text{train}}$, $\text{CVaR}_z$); dashed arrows denote test-time/online data. The base forecaster is used twice — to produce training residuals for calibration and test predictions for inference. At test time the residual is reconstructed without leakage as $\varepsilon(t{-}1) = \text{lag}_1(t) - \hat{d}_{\text{base}}(t{-}1)$, the buffer $b(t) = \sigma_t \cdot \text{CVaR}_z$ is added to the base prediction, and the result is rounded up to provisioned capacity. Static-P90 is evaluated as a constant baseline and is the one forecaster not wrapped, since its constant prediction yields no residual structure for the rolling estimator. The anchor configuration ($\alpha = 0.99$, $W = 30$, $u = P_{90}$) is frozen across both Azure and Huawei. (*IMAGE: graphs/architecture/system_architecture.png — vector source at graphs/architecture/system_architecture.pdf; regenerate via `python scripts/generate_architecture_diagram.py`*)

**Fig. 2.** Azure Functions 2019 demand time series (invocations per minute) with chronological train/validation/test split boundaries. (*graphs/preprocessing/azure/timeseries_plot.png*)

**Fig. 3.** Demand distribution histogram for the Azure Functions 2019 trace, showing right-skewness characteristic of cloud workloads. (*graphs/preprocessing/azure/histogram_plot.png*)

**Fig. 4.** Regional demand decomposition across five Huawei Cloud function regions (R1–R5), illustrating inter-regional heterogeneity. (*graphs/preprocessing/huawei/region_decomposition.png*)

**Fig. 5.** Prediction error distributions for all six Phase 1 baselines on the Azure test set. All models exhibit right-skewed residuals with visible heavy tails. (*graphs/phase1/azure/prediction_error_distribution.png*)

**Fig. 6.** Dynamic buffer time series for RiskAware(TCN) on the Azure test set. The buffer $b[t] = \sigma_t \cdot \text{CVaR}_z$ adapts to local forecast uncertainty. (*graphs/phase2/azure/dynamic_buffer.png*)

**Fig. 7.** SLA comparison across all models before and after EVT-CVaR wrapping (Phase 1 vs. Phase 2). (*graphs/phase2/azure/sla_comparison.png*)

**Fig. 8.** Sensitivity surface showing request SLA and total cost across 30 hyperparameter configurations ($\alpha$, $W$, threshold percentile). (*graphs/phase3/azure/sensitivity_curves.png*)

**Fig. 9.** Interaction plots for the three-factor sensitivity analysis, demonstrating near-inert effects of $W$ and threshold percentile. (*graphs/phase3/azure/interaction_plots.png*)

**Fig. 10.** Ablation 2×2 heatmap showing request SLA and total cost for each factorial condition (C0–C4) for both Reactive and TCN models. (*graphs/phase4/azure/ablation_2x2_heatmap.png*)

**Fig. 11.** Incremental per-component contribution of the ablation factors (ΔSLA and Δcost for each C0→C1→…→C4 transition), isolating the effect of adding any buffer, EVT calibration, and dynamic volatility. (*graphs/phase4/azure/ablation_incremental.png*)

**Fig. 12.** Cross-dataset cold-start reduction achieved by the RiskAware wrapper, showing 95–99% reduction across Azure and Huawei datasets. (*graphs/phase5/cold_start_reduction.png*)

**Fig. 13.** Tail-heaviness comparison across all datasets. The EVT-to-Gaussian ratio ($\text{CVaR}_z / K_{\text{Gaussian}}$) exceeds 1.0 in all 14 model–dataset combinations. (*graphs/phase5/tail_heaviness_comparison.png*)

**Fig. 14.** EVT-to-Gaussian multiplier ratio ($\text{CVaR}_z / K_{\text{Gaussian}}$) per dataset and model, quantifying how much larger the EVT-calibrated buffer is than the matched-confidence Gaussian buffer. (*graphs/phase5/evt_multiplier_comparison.png*)

---

## FIGURE → FILE MAP (quick reference for insertion)

| Fig. | Exact file to insert |
|------|----------------------|
| Fig. 1 | `graphs/architecture/system_architecture.png` (vector: `.pdf`) |
| Fig. 2 | `graphs/preprocessing/azure/timeseries_plot.png` |
| Fig. 3 | `graphs/preprocessing/azure/histogram_plot.png` |
| Fig. 4 | `graphs/preprocessing/huawei/region_decomposition.png` |
| Fig. 5 | `graphs/phase1/azure/prediction_error_distribution.png` |
| Fig. 6 | `graphs/phase2/azure/dynamic_buffer.png` |
| Fig. 7 | `graphs/phase2/azure/sla_comparison.png` |
| Fig. 8 | `graphs/phase3/azure/sensitivity_curves.png` |
| Fig. 9 | `graphs/phase3/azure/interaction_plots.png` |
| Fig. 10 | `graphs/phase4/azure/ablation_2x2_heatmap.png` |
| Fig. 11 | `graphs/phase4/azure/ablation_incremental.png` |
| Fig. 12 | `graphs/phase5/cold_start_reduction.png` |
| Fig. 13 | `graphs/phase5/tail_heaviness_comparison.png` |
| Fig. 14 | `graphs/phase5/evt_multiplier_comparison.png` |

## AVAILABLE BUT UNUSED IMAGES (optional additions)

These figures exist in `graphs/` but are not currently placed in the manuscript. The strongest candidates if you want to add more figures, grouped by what they would support:

- **Ablation (Phase 4):** `graphs/phase4/azure/ablation_sla.png`, `graphs/phase4/azure/ablation_cost.png`, `graphs/phase4/azure/ablation_buffer_profiles.png`
- **Cross-dataset EVT (Phase 5):** `graphs/phase5/regional_evt_heatmap.png` (ξ heatmap across 7 datasets × models — strong companion to Table VIII), `graphs/phase5/cross_dataset_phase2_sla.png`, `graphs/phase5/evt_xi_summary.png`
- **Phase 1 baselines:** `graphs/phase1/azure/cost_comparison.png`, `graphs/phase1/azure/extreme_event_analysis.png`, `graphs/phase1/azure/cold_start_timeline.png`, `graphs/phase1/azure/baseline_vs_actual.png`, `graphs/phase1/azure/demand_distribution.png`
- **Phase 2 risk-aware:** `graphs/phase2/azure/cost_comparison.png`, `graphs/phase2/azure/buffer_distribution.png`, `graphs/phase2/azure/prediction_overlay.png`
- **Phase 3 sensitivity:** `graphs/phase3/azure/sensitivity_extreme_sla.png`, `graphs/phase3/azure/robustness_overview.png`, `graphs/phase3/azure/buffer_sensitivity.png`
- **Per-region preprocessing:** `graphs/preprocessing/huawei/{combined,R1,R2,R3,R4,R5}/timeseries_plot.png` and `.../histogram_plot.png` (12 files — useful only if you add a per-region appendix)
