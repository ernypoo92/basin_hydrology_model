# Hydrologic Time-Series Analysis, Depletions Accounting, and Stochastic Projection Methodology

## Overview
This document outlines the complete mathematical framework and progressive modeling workflow for evaluating basin-level streamflow time series, accounting for out-of-state depletions, and generating 10-year stochastic projections across **Dry**, **Median**, and **Wet** hydrologic regimes.

The script reads `Water Budget.xlsx` when present: statewide annual natural supply is the sum of the `Yeilds` sheet across all subareas (ac-ft converted to TAF), and out-of-state supply reductions are the sum of Bear River depletions occurring in Idaho and Wyoming plus Colorado-system yield in excess of Utah's usable Colorado River Compact apportionment (1,369 TAF/yr). The resulting net annual supply entering Utah ($S_{\text{UT}}$) averages roughly 6 million ac-ft. If the workbook is absent, the script falls back to synthetic illustrative data.

Run `python basin_hydrology_model.py` to generate the existing 10-year outputs, plus `projection_summary_through_2050.csv` and `fig3_pre_vs_post_depletions_through_2050.png`. The 2050 schedule spans from the year after the final historical observation through 2050. A fixed seed makes each run reproducible, but the first five or ten years of a longer simulation need not match separately generated shorter simulations because the random draws are arranged differently.

These are scenario projections, not guaranteed predictions: the model assumes the historical log-normal AR(1) parameters remain stationary, does not extrapolate the fitted OLS trend, and extends the illustrative linear depletion schedule and regime adjustments through year ten. Parameter uncertainty, climate change, and changes to actual water rights or demand are not modeled.

The methodology follows a sequential diagnostic approach:
1. **Deterministic Trend & Persistence Analysis:** Evaluating non-stationarity via Ordinary Least Squares (OLS) linear regression and quantifying short-term memory via lag-1 autocorrelation.
2. **Distributional Fitting & Skewness Evaluation:** Comparing Gaussian (Normal) and Log-Normal probability density functions to capture positive skewness and enforce non-negativity in flow volumes.
3. **Basin-Level Parameter Calibration:** Estimating historical statistical moments in both real and log-transformed spaces.
4. **Out-of-State Depletions Accounting:** Constructing water-balance mass conservation tables to transition from natural (pre-depletion) to impaired (post-depletion) flow regimes.
5. **10-Year Stochastic Simulation:** Generating Monte Carlo ensembles using first-order autoregressive ($\text{AR}(1)$) models in log-space to project regime quantiles over a 10-year planning horizon.

---

## Step 1: Time-Series Trend & Lag-1 Autocorrelation

Let $Q_t$ represent the annual (or seasonal) basin-level streamflow volume at water year $t$, for $t = 1, 2, \dots, N$.

### 1.1 Ordinary Least Squares (OLS) Linear Trend
To test for a deterministic linear trend over time, we fit the linear model:

$$Q_t = \beta_0 + \beta_1 t + \epsilon_t$$

where:
* $\beta_0$ is the intercept (baseline flow at $t = 0$),
* $\beta_1$ is the slope representing the annual rate of change in streamflow ($\text{volume}/\text{year}$),
* $\epsilon_t$ is the residual error term at time $t$.

The parameters $\hat{\beta}_0$ and $\hat{\beta}_1$ are estimated by minimizing the sum of squared residuals $\sum_{t=1}^N (Q_t - \hat{Q}_t)^2$:

$$\hat{\beta}_1 = \frac{\sum_{t=1}^N (t - \bar{t})(Q_t - \bar{Q})}{\sum_{t=1}^N (t - \bar{t})^2}, \qquad \hat{\beta}_0 = \bar{Q} - \hat{\beta}_1 \bar{t}$$

where $\bar{t} = \frac{1}{N}\sum_{t=1}^N t$ and $\bar{Q} = \frac{1}{N}\sum_{t=1}^N Q_t$.

#### Goodness-of-Fit and Hypothesis Testing
* **Coefficient of Determination ($R^2$):** Measures the proportion of total variance explained by the linear time trend:
  $$R^2 = 1 - \frac{\sum_{t=1}^N (Q_t - \hat{Q}_t)^2}{\sum_{t=1}^N (Q_t - \bar{Q})^2}$$
* **Trend Significance ($t$-statistic and $p$-value):** We test the null hypothesis $H_0: \beta_1 = 0$ (no deterministic trend) against $H_a: \beta_1 \neq 0$:
  $$t_{\text{stat}} = \frac{\hat{\beta}_1}{\text{SE}(\hat{\beta}_1)}, \qquad \text{SE}(\hat{\beta}_1) = \sqrt{\frac{\frac{1}{N-2}\sum_{t=1}^N \hat{\epsilon}_t^2}{\sum_{t=1}^N (t - \bar{t})^2}}$$
  If the two-tailed $p$-value exceeds the significance threshold ($\alpha = 0.05$), a purely deterministic linear projection is rejected in favor of a stationary or stochastic representation, as linear extrapolation over long horizons can produce physically unrealistic values (e.g., negative flows).

### 1.2 Lag-1 Autocorrelation ($\rho_1$)
Hydrologic systems exhibit persistence (memory) due to watershed storage, groundwater baseflow, and multi-year snowpack/soil moisture carryover. The sample lag-1 autocorrelation coefficient $r_1$ quantifies the linear dependence between consecutive water years ($Q_t$ and $Q_{t-1}$):

$$r_1 = \frac{\sum_{t=2}^N (Q_t - \bar{Q})(Q_{t-1} - \bar{Q})}{\sum_{t=1}^N (Q_t - \bar{Q})^2}$$

#### Statistical Significance of Persistence
Under the null hypothesis of an independent, identically distributed (white noise) series, the approximate 95% confidence bounds for $r_1$ are:

$$\text{CI}_{95\%} = -\frac{1}{N} \pm \frac{1.96}{\sqrt{N}}$$

If $r_1$ falls outside these bounds (typically $r_1 > 0.25$ for moderate sample sizes), the series exhibits statistically significant persistence that must be preserved in stochastic projections via an autoregressive structure.

---

## Step 2: Normal vs. Log-Normal Distribution Comparison

Annual streamflow data are bounded below by zero ($Q_t > 0$) and typically exhibit positive skewness ($\gamma_1 > 0$) due to extreme wet years.

### 2.1 Normal (Gaussian) Distribution
A Normal distribution $Q \sim \mathcal{N}(\mu, \sigma^2)$ has the probability density function (PDF):

$$f_{\mathcal{N}}(q \mid \mu, \sigma) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left( -\frac{(q - \mu)^2}{2\sigma^2} \right), \qquad q \in (-\infty, +\infty)$$

**Limitations in Hydrology:**
1. Symmetric around the mean ($\gamma_1 = 0$), underestimating the probability of extreme high-flow events.
2. Assigns non-zero probability density to physically impossible negative streamflows ($P(Q < 0) > 0$) when the coefficient of variation $C_v = \sigma / \mu$ is large.

### 2.2 Log-Normal Distribution
If the natural logarithm of streamflow $Y_t = \ln(Q_t)$ follows a Normal distribution $Y \sim \mathcal{N}(\mu_Y, \sigma_Y^2)$, then $Q_t$ follows a 2-parameter Log-Normal distribution $Q \sim \text{LogNormal}(\mu_Y, \sigma_Y^2)$ with PDF:

$$f_{\text{LN}}(q \mid \mu_Y, \sigma_Y) = \frac{1}{q \sigma_Y \sqrt{2\pi}} \exp\left( -\frac{(\ln(q) - \mu_Y)^2}{2\sigma_Y^2} \right), \qquad q \in (0, +\infty)$$

**Advantages in Hydrology:**
1. Strictly positive support ($q > 0$), eliminating negative simulated flows.
2. Naturally captures positive right-skewness, where the skewness $\gamma_1$ is governed by $\sigma_Y$:
   $$\gamma_1 = \left(e^{\sigma_Y^2} + 2\right)\sqrt{e^{\sigma_Y^2} - 1}$$

### 2.3 Goodness-of-Fit Metrics
To objectively compare the Normal and Log-Normal fits against empirical observations:
* **Log-Likelihood ($\ell$):**
  $$\ell(\theta) = \sum_{t=1}^N \ln f(Q_t \mid \theta)$$
* **Akaike Information Criterion ($\text{AIC}$):** Penalizes model complexity ($k = 2$ parameters for both distributions):
  $$\text{AIC} = 2k - 2\ell(\hat{\theta})$$
  The distribution with the lower $\text{AIC}$ provides a superior fit to the empirical basin data.
* **Kolmogorov-Smirnov ($D_{\text{KS}}$) Statistic:** Measures the maximum vertical distance between the empirical cumulative distribution function $F_N(q)$ and the theoretical CDF $F(q)$:
  $$D_{\text{KS}} = \sup_{q} \left| F_N(q) - F(q) \right|$$

---

## Step 3: Basin-Level Parameter Calibration

For the stochastic model, we calibrate parameters in both real space and log-transformed space ($Y_t = \ln(Q_t)$) using Maximum Likelihood Estimation (MLE) and method-of-moments identities.

### 3.1 Real-Space Moments
* **Sample Mean:** $\hat{\mu}_Q = \frac{1}{N} \sum_{t=1}^N Q_t$
* **Sample Standard Deviation:** $\hat{\sigma}_Q = \sqrt{\frac{1}{N-1} \sum_{t=1}^N (Q_t - \hat{\mu}_Q)^2}$
* **Sample Skewness:** $\hat{\gamma}_Q = \frac{N}{(N-1)(N-2)} \sum_{t=1}^N \left(\frac{Q_t - \hat{\mu}_Q}{\hat{\sigma}_Q}\right)^3$

### 3.2 Log-Space Parameters
Transforming the pre-depletion (natural) flow series via $Y_t = \ln(Q_t)$:
* **Log-Space Mean:**
  $$\hat{\mu}_Y = \frac{1}{N} \sum_{t=1}^N \ln(Q_t)$$
* **Log-Space Standard Deviation:**
  $$\hat{\sigma}_Y = \sqrt{\frac{1}{N-1} \sum_{t=1}^N \left(\ln(Q_t) - \hat{\mu}_Y\right)^2}$$
* **Log-Space Lag-1 Autocorrelation ($\hat{\phi}_1$):**
  $$\hat{\phi}_1 = \frac{\sum_{t=2}^N (Y_t - \hat{\mu}_Y)(Y_{t-1} - \hat{\mu}_Y)}{\sum_{t=1}^N (Y_t - \hat{\mu}_Y)^2}$$

### 3.3 Theoretical Moment Transformation
To verify consistency between log-space calibration and real-space physical volumes, the theoretical real-space mean $\mu_{Q,\text{theo}}$, median $M_{Q,\text{theo}}$, and variance $\sigma^2_{Q,\text{theo}}$ derived from $(\hat{\mu}_Y, \hat{\sigma}_Y)$ are:

$$\mu_{Q,\text{theo}} = \exp\left(\hat{\mu}_Y + \frac{\hat{\sigma}_Y^2}{2}\right), \qquad M_{Q,\text{theo}} = \exp(\hat{\mu}_Y), \qquad \sigma^2_{Q,\text{theo}} = \left(\exp(\hat{\sigma}_Y^2) - 1\right) \exp\left(2\hat{\mu}_Y + \hat{\sigma}_Y^2\right)$$

---

## Step 4: Out-of-State Depletions Accounting

In transboundary river basins, upstream or out-of-state consumptive uses (e.g., irrigated agriculture, municipal exports, reservoir evaporation, and industrial diversions) reduce the natural water supply available to the downstream basin.

### 4.1 Mass-Balance Conservation Equation
For any historical or projected water year $t$, the relationship between **Pre-Depletion (Natural) Flow** ($Q_t^{\text{pre}}$), **Out-of-State Depletions** ($D_t^{\text{out}}$), and **Post-Depletion (Available) Flow** ($Q_t^{\text{post}}$) is governed by:

$$Q_t^{\text{post}} = \max\left(0, \; Q_t^{\text{pre}} - D_t^{\text{out}}\right)$$

where total out-of-state depletions represent the sum of individual upstream sectoral or state-level demands:

$$D_t^{\text{out}} = \sum_{j=1}^{M} d_{j,t}$$

Here, $d_{j,t}$ denotes the depletion volume from out-of-state entity/sector $j$ in year $t$.

### 4.2 Depletion Accounting & Projection Schedules
When projecting 10 years into the future ($h = 1, 2, \dots, 10$), out-of-state depletions may follow one of two operational representations in the accounting tables:
1. **Scheduled / Compact Demand ($D_{T+h}^{\text{out}}$):** Fixed or linearly ramping compact entitlements based on current water rights and interstate agreements.
2. **Flow-Dependent Shortage Curtailment:** During extreme **Dry** hydrologic regimes where $Q_{T+h}^{\text{pre}}$ falls below compact delivery thresholds, depletions may be capped by physical supply availability or compact curtailment rules:
   $$D_{T+h}^{\text{out, eff}} = \min\left(D_{T+h}^{\text{sched}}, \; \eta \cdot Q_{T+h}^{\text{pre}}\right)$$
   where $\eta \in (0, 1]$ represents the maximum allowable diversion fraction under compact priority rules.

---

The implemented schedule uses illustrative linear increases in compact obligations, exports, and transit losses, with an 18% return credit. It applies 88%, 100%, or 108% of the resulting net depletion in dry, central, or wet conditions, respectively; the alternative diversion cap above is not implemented.

## Step 5: 10-Year Stochastic Projections & Regime Envelopes

To project streamflow 10 years beyond the final historical observation ($t = T$), we generate an ensemble of $S$ synthetic traces (e.g., $S = 10,000$ Monte Carlo realizations) for horizons $h = 1, 2, \dots, 10$.

### 5.1 Log-Space $\text{AR}(1)$ Generating Process
For each simulation trace $s \in \{1, \dots, S\}$ and forecast step $h \in \{1, \dots, 10\}$, the log-space flow $Y_{T+h}^{(s)}$ evolves according to a stationary first-order autoregressive process conditioned on the last observed water year $Y_T = \ln(Q_T^{\text{pre}})$:

$$Y_{T+h}^{(s)} = \hat{\mu}_Y + \hat{\phi}_1 \left(Y_{T+h-1}^{(s)} - \hat{\mu}_Y\right) + \sigma_\varepsilon Z_{T+h}^{(s)}$$

where:
* $Y_{T}^{(s)} = \ln(Q_T^{\text{pre}})$ initializes every trace at the exact observed terminal condition,
* $Z_{T+h}^{(s)} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1)$ is a standard normal white-noise innovation,
* $\sigma_\varepsilon$ is the innovation standard deviation scaled to preserve the unconditional variance $\hat{\sigma}_Y^2$:
  $$\sigma_\varepsilon = \hat{\sigma}_Y \sqrt{1 - \hat{\phi}_1^2}$$

### 5.2 Back-Transformation & Depletion Application
Each simulated log-flow is exponentiated back into physical volumetric units to obtain the **Pre-Depletion Ensemble**:

$$Q_{T+h}^{\text{pre},(s)} = \exp\left(Y_{T+h}^{(s)}\right)$$

Out-of-state depletions are then subtracted across every trace $s$ and forecast year $h$ to produce the **Post-Depletion Ensemble**:

$$Q_{T+h}^{\text{post},(s)} = \max\left(0, \; Q_{T+h}^{\text{pre},(s)} - D_{T+h}^{\text{out},(s)}\right)$$

### 5.3 Hydrologic Regime Quantile Definitions
At each projection horizon $h \in \{1, \dots, 10\}$, empirical quantiles are extracted across the $S$ ensemble members for both the Pre-Depletion and Post-Depletion distributions to define the planning envelopes:

| Hydrologic Regime | Quantile ($p$) | Mathematical Definition | Operational Interpretation |
| :--- | :---: | :--- | :--- |
| **Extreme Dry (Lower Bound)** | $p = 0.10$ | $Q_{T+h}^{(0.10)} = F_{Q_{T+h}}^{-1}(0.10)$ | 10th percentile; 90% exceedance probability (severe drought risk) |
| **Dry Regime Band** | $p \in [0.10, 0.25]$ | $\left[Q_{T+h}^{(0.10)}, \; Q_{T+h}^{(0.25)}\right]$ | Lower quartile drought planning region |
| **Median (Most Likely)** | $p = 0.50$ | $Q_{T+h}^{(0.50)} = F_{Q_{T+h}}^{-1}(0.50)$ | 50th percentile; 50% exceedance probability (central tendency) |
| **Wet Regime Band** | $p \in [0.75, 0.90]$ | $\left[Q_{T+h}^{(0.75)}, \; Q_{T+h}^{(0.90)}\right]$ | Upper quartile surplus/flood planning region |
| **Extreme Wet (Upper Bound)** | $p = 0.90$ | $Q_{T+h}^{(0.90)} = F_{Q_{T+h}}^{-1}(0.90)$ | 90th percentile; 10% exceedance probability (high-flow storage/spill risk) |

---

## Summary of Progressive Modeling Workflow

```text
[Historical Basin Flow Q_t]
       │
       ├──► Step 1: OLS Linear Regression (Trend slope β_1, R², p-value) & Lag-1 Autocorrelation (r_1)
       │
       ├──► Step 2: Distribution Fitting (Normal vs. Log-Normal PDFs, AIC, KS Goodness-of-Fit)
       │
       ├──► Step 3: Basin Parameter Calibration (Real-space moments & Log-space μ_Y, σ_Y, φ_1)
       │
       ├──► Step 4: Out-of-State Depletions Accounting (Mass balance: Q_post = Q_pre - D_out)
       │
       └──► Step 5: 10-Year Monte Carlo AR(1) Simulation (Pre- vs. Post-Depletion Dry/Median/Wet Envelopes)
```