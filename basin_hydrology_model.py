"""
Basin-Level Hydrologic Stochastic Modeling & Depletion Projection Pipeline
===========================================================================
This progressive modeling script demonstrates how to analyze historical basin water
supply/flow time series, test trend assumptions, compare distributional fits,
calibrate basin-level stochastic parameters, account for out-of-state depletions,
and generate probabilistic projections through 2050 (Dry, Median, Wet regimes).

Author: Hydrologic Modeling Pipeline
Usage: Run directly in VS Code or terminal (`python basin_hydrology_model.py`).
Dependencies: numpy, pandas, scipy, matplotlib, openpyxl (for Water Budget.xlsx)
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Set consistent plotting aesthetics
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

# Utah water-budget accounting constants
UTAH_COLORADO_COMPACT_CAP_TAF = 1369.0  # Utah's usable Upper Colorado River Compact apportionment (TAF/yr)
COLORADO_SYSTEM_BASINS = ['Uintah', 'West Colorado River', 'Southeast Colorado River']
BEAR_RIVER_OOS_STATES = ['Idaho', 'Wyoming']


# ==============================================================================
# STEP 0: SYNTHETIC HISTORICAL BASIN DATA GENERATION (REPLACE WITH REAL DATA)
# ==============================================================================
def generate_synthetic_basin_data(start_year: int = 1975, end_year: int = 2025, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic annual basin natural flow data (in Thousand Acre-Feet, TAF)
    exhibiting right-skewness (log-normal behavior) and mild persistence (AR(1)).
    """
    np.random.seed(seed)
    years = np.arange(start_year, end_year + 1)
    n = len(years)

    # Underlying log-space parameters (mean ~ 1,200 TAF, CV ~ 0.35)
    mu_log = 7.05
    sigma_log = 0.34
    phi = 0.28  # True lag-1 persistence

    # Generate AR(1) process in log-space
    z = np.zeros(n)
    eps = np.random.normal(0, 1, n)
    z[0] = eps[0]
    for t in range(1, n):
        z[t] = phi * z[t - 1] + np.sqrt(1 - phi**2) * eps[t]

    # Transform to physical flow space (TAF)
    natural_flow_taf = np.exp(mu_log + sigma_log * z)

    df = pd.DataFrame({
        'Year': years,
        'Natural_Flow_TAF': np.round(natural_flow_taf, 2)
    })
    return df


# ==============================================================================
# STEP 0 (REAL DATA): LOAD STATEWIDE WATER BUDGET WORKBOOK
# ==============================================================================
def load_utah_water_budget_data(xlsx_path: str = "Water Budget.xlsx") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the statewide Water Budget workbook and returns:
      1. df_basin: annual statewide natural supply ('Yeilds' sheet summed across all
         subareas) as Year / Natural_Flow_TAF in thousand acre-feet (TAF).
      2. oos_history: annual out-of-state supply reductions, composed of
         - Bear River depletions occurring in Idaho & Wyoming, and
         - Colorado River Compact cap excess: Colorado-system yield above Utah's
           usable compact apportionment, which cannot be depleted in-state.
    """
    yields_raw = pd.read_excel(xlsx_path, sheet_name='Yeilds')
    budget_raw = pd.read_excel(xlsx_path, sheet_name='Sheet1')

    # Statewide annual yield (ac-ft -> TAF)
    annual_yield = yields_raw.groupby('Year')['Value'].sum() / 1000.0

    # Bear River out-of-state (Idaho + Wyoming) depletions (ac-ft -> TAF)
    bear_mask = (
        (budget_raw['Basin'] == 'Bear River')
        & (budget_raw['State'].isin(BEAR_RIVER_OOS_STATES))
        & (budget_raw['Variable'].str.contains('Depletions', na=False))
    )
    bear_oos = budget_raw[bear_mask].groupby('Year')['Value'].sum() / 1000.0
    bear_oos = bear_oos.reindex(annual_yield.index).fillna(0.0)

    # Colorado-system yield above Utah's compact cap is not usable in-state
    co_yield = (
        yields_raw[yields_raw['Basin'].isin(COLORADO_SYSTEM_BASINS)]
        .groupby('Year')['Value'].sum() / 1000.0
    )
    cap_excess = (co_yield - UTAH_COLORADO_COMPACT_CAP_TAF).clip(lower=0.0)
    cap_excess = cap_excess.reindex(annual_yield.index).fillna(0.0)

    df_basin = pd.DataFrame({
        'Year': annual_yield.index.astype(int),
        'Natural_Flow_TAF': np.round(annual_yield.values, 2)
    }).sort_values('Year').reset_index(drop=True)

    oos_history = pd.DataFrame({
        'Year': annual_yield.index.astype(int),
        'Bear_River_OOS_Depletion_TAF': np.round(bear_oos.values, 2),
        'Compact_Cap_Excess_TAF': np.round(cap_excess.values, 2),
        'Total_OOS_Reduction_TAF': np.round((bear_oos + cap_excess).values, 2)
    }).sort_values('Year').reset_index(drop=True)

    print("=" * 80)
    print("STEP 0: LOADED STATEWIDE WATER BUDGET DATA")
    print("=" * 80)
    print(f"Workbook                     : {xlsx_path}")
    print(f"Period of Record             : {df_basin['Year'].iloc[0]} - {df_basin['Year'].iloc[-1]} ({len(df_basin)} years)")
    print(f"Mean Statewide Yield         : {df_basin['Natural_Flow_TAF'].mean():,.1f} TAF")
    print(f"Mean Bear River OOS Depl.    : {oos_history['Bear_River_OOS_Depletion_TAF'].mean():,.1f} TAF")
    print(f"Mean Compact Cap Excess      : {oos_history['Compact_Cap_Excess_TAF'].mean():,.1f} TAF")
    net_sut = df_basin['Natural_Flow_TAF'] - oos_history['Total_OOS_Reduction_TAF']
    print(f"Mean Net Supply to Utah (S_UT): {net_sut.mean():,.1f} TAF\n")

    return df_basin, oos_history


# ==============================================================================
# STEP 1: TIME SERIES TREND (OLS LINEAR REGRESSION) & LAG-1 AUTOCORRELATION
# ==============================================================================
def analyze_time_series_trend(df: pd.DataFrame) -> dict:
    """
    Fits an Ordinary Least Squares (OLS) linear trend to the historical flow series,
    extracts full regression diagnostics, and computes the Lag-1 autocorrelation (r_1)
    along with its 95% white-noise significance bounds.
    """
    print("=" * 80)
    print("STEP 1: TIME SERIES LINEAR TREND & LAG-1 AUTOCORRELATION DIAGNOSTICS")
    print("=" * 80)

    x = df['Year'].values
    y = df['Natural_Flow_TAF'].values
    n = len(y)

    # Ordinary Least Squares Linear Regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2
    trend_line = intercept + slope * x
    residuals = y - trend_line

    # Lag-1 Autocorrelation on raw series and detrended residuals
    lag1_raw = pd.Series(y).autocorr(lag=1)
    lag1_resid = pd.Series(residuals).autocorr(lag=1)

    # 95% confidence threshold for white noise: +/- 1.96 / sqrt(N)
    sig_bound = 1.96 / np.sqrt(n)

    results = {
        'n': n,
        'slope': slope,
        'intercept': intercept,
        'r_value': r_value,
        'r_squared': r_squared,
        'p_value': p_value,
        'std_err': std_err,
        'trend_line': trend_line,
        'residuals': residuals,
        'lag1_raw': lag1_raw,
        'lag1_resid': lag1_resid,
        'sig_bound': sig_bound
    }

    print(f"Sample Size (N)              : {n} years ({x[0]} - {x[-1]})")
    print(f"Mean Annual Flow             : {np.mean(y):,.2f} TAF")
    print(f"Standard Deviation           : {np.std(y, ddof=1):,.2f} TAF")
    print("-" * 50)
    print(f"OLS Slope (beta_1)           : {slope:+.4f} TAF/year")
    print(f"OLS Intercept (beta_0)       : {intercept:,.2f} TAF")
    print(f"Pearson Correlation (r)      : {r_value:.4f}")
    print(f"Coefficient of Det. (R^2)    : {r_squared:.4f}")
    print(f"Two-sided p-value            : {p_value:.4f} ({'Significant' if p_value < 0.05 else 'Not Statistically Significant at alpha=0.05'})")
    print(f"Standard Error of Slope      : {std_err:.4f} TAF/year")
    print("-" * 50)
    print(f"Lag-1 Autocorrelation (Raw)  : {lag1_raw:.4f}")
    print(f"Lag-1 Autocorrelation (Resid): {lag1_resid:.4f}")
    print(f"95% White-Noise Bound        : +/- {sig_bound:.4f}")
    print(f"Persistence Assessment       : {'Significant AR(1) persistence detected' if abs(lag1_raw) > sig_bound else 'Weak/Moderate persistence (within 95% white-noise bounds)'}\n")

    return results


def plot_time_series_trend(df: pd.DataFrame, ts_stats: dict, save_path: str = "fig1_time_series_trend.png"):
    """
    Generates Figure 1: Pure time series view showing observed flows, OLS linear trend,
    95% confidence band around the regression line, and mean baseline.
    """
    x = df['Year'].values
    y = df['Natural_Flow_TAF'].values
    trend = ts_stats['trend_line']
    n = ts_stats['n']

    # Calculate 95% confidence interval for the regression line
    t_crit = stats.t.ppf(0.975, df=n - 2)
    s_err = np.sqrt(np.sum(ts_stats['residuals']**2) / (n - 2))
    x_mean = np.mean(x)
    ci = t_crit * s_err * np.sqrt(1/n + (x - x_mean)**2 / np.sum((x - x_mean)**2))

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(x, y, marker='o', markersize=4.5, linewidth=1.4, color='#1f4e78', alpha=0.85, label='Observed Annual Basin Flow')
    ax.plot(x, trend, linestyle='--', linewidth=2.2, color='#c0392b',
            label=f"OLS Linear Trend ({ts_stats['slope']:+.2f} TAF/yr, p={ts_stats['p_value']:.3f})")
    ax.fill_between(x, trend - ci, trend + ci, color='#c0392b', alpha=0.15, label='95% Trend Confidence Interval')
    ax.axhline(np.mean(y), color='#2e7d32', linestyle=':', linewidth=1.5, label=f"Historical Mean ({np.mean(y):,.0f} TAF)")

    # Annotate Lag-1 and R^2 stats directly on chart
    stats_box = (
        f"Regression & Persistence Summary\n"
        f"• Slope: {ts_stats['slope']:+.2f} TAF/yr (R² = {ts_stats['r_squared']:.3f})\n"
        f"• Lag-1 Autocorr (r₁): {ts_stats['lag1_raw']:.3f}\n"
        f"• 95% Noise Bound: ±{ts_stats['sig_bound']:.3f}"
    )
    ax.text(0.02, 0.96, stats_box, transform=ax.transAxes, fontsize=9.5,
            verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8f9fa', edgecolor='#adb5bd'))

    ax.set_title("Historical Basin Flow Time Series & Linear Trend Attempt", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Water Year", fontsize=11, fontweight='bold')
    ax.set_ylabel("Annual Natural Flow (TAF)", fontsize=11, fontweight='bold')
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax.legend(loc='upper right', frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)
    print(f"[Saved Chart] {save_path}")


# ==============================================================================
# STEP 2: DISTRIBUTIONAL COMPARISON (NORMAL VS. LOG-NORMAL) & BASIN PARAMETERS
# ==============================================================================
def fit_distributions_and_basin_params(df: pd.DataFrame, ts_stats: dict) -> dict:
    """
    Fits both Normal and 2-Parameter Log-Normal distributions to historical flow data,
    computes goodness-of-fit metrics (KS-test, AIC, BIC, Skewness), and extracts
    calibrated basin-level parameters for stochastic modeling.
    """
    print("=" * 80)
    print("STEP 2: NORMAL VS. LOG-NORMAL FIT & BASIN-LEVEL PARAMETER CALIBRATION")
    print("=" * 80)

    y = df['Natural_Flow_TAF'].values
    n = len(y)

    # 1. Normal Distribution Fit (MLE)
    norm_mu, norm_sigma = stats.norm.fit(y)
    norm_ll = np.sum(stats.norm.logpdf(y, loc=norm_mu, scale=norm_sigma))
    norm_aic = 2 * 2 - 2 * norm_ll
    norm_bic = 2 * np.log(n) - 2 * norm_ll
    ks_norm_stat, ks_norm_p = stats.kstest(y, stats.norm(loc=norm_mu, scale=norm_sigma).cdf)

    # 2. Log-Normal Distribution Fit (MLE via log-transformed data)
    log_y = np.log(y)
    mu_log = np.mean(log_y)
    sigma_log = np.std(log_y, ddof=1)  # Unbiased sample std in log space
    # Note: scipy.stats.lognorm uses s=sigma_log, scale=exp(mu_log)
    lnorm_ll = np.sum(stats.lognorm.logpdf(y, s=sigma_log, loc=0, scale=np.exp(mu_log)))
    lnorm_aic = 2 * 2 - 2 * lnorm_ll
    lnorm_bic = 2 * np.log(n) - 2 * lnorm_ll
    ks_lnorm_stat, ks_lnorm_p = stats.kstest(y, stats.lognorm(s=sigma_log, loc=0, scale=np.exp(mu_log)).cdf)

    # 3. Basin-Level Stochastic Parameters (Log-Space AR(1) Calibration)
    lag1_log = pd.Series(log_y).autocorr(lag=1)
    # Use positive persistence if statistically meaningful, else retain empirical phi
    phi_log = max(0.0, lag1_log)

    # Theoretical moments of fitted Log-Normal
    lnorm_mean = np.exp(mu_log + 0.5 * sigma_log**2)
    lnorm_median = np.exp(mu_log)
    lnorm_std = lnorm_mean * np.sqrt(np.exp(sigma_log**2) - 1)
    sample_skew = stats.skew(y)

    basin_params = {
        # Normal params
        'norm_mu': norm_mu,
        'norm_sigma': norm_sigma,
        'norm_aic': norm_aic,
        'norm_bic': norm_bic,
        'ks_norm_stat': ks_norm_stat,
        'ks_norm_p': ks_norm_p,
        # Log-normal params
        'mu_log': mu_log,
        'sigma_log': sigma_log,
        'lnorm_aic': lnorm_aic,
        'lnorm_bic': lnorm_bic,
        'ks_lnorm_stat': ks_lnorm_stat,
        'ks_lnorm_p': ks_lnorm_p,
        # Basin stochastic parameters
        'lnorm_mean': lnorm_mean,
        'lnorm_median': lnorm_median,
        'lnorm_std': lnorm_std,
        'cv': lnorm_std / lnorm_mean,
        'skewness': sample_skew,
        'phi_log': phi_log,
        'innovation_sigma': sigma_log * np.sqrt(1 - phi_log**2)
    }

    print("Distributional Goodness-of-Fit Comparison:")
    print(f"  {'Metric':<26} | {'Normal Fit':<18} | {'Log-Normal Fit':<18}")
    print("  " + "-" * 68)
    print(f"  {'Location / Mean Param':<26} | {norm_mu:>14,.2f} TAF | {mu_log:>14.4f} (ln)")
    print(f"  {'Scale / Std Dev Param':<26} | {norm_sigma:>14,.2f} TAF | {sigma_log:>14.4f} (ln)")
    print(f"  {'AIC (Lower is better)':<26} | {norm_aic:>18.2f} | {lnorm_aic:>18.2f}")
    print(f"  {'BIC (Lower is better)':<26} | {norm_bic:>18.2f} | {lnorm_bic:>18.2f}")
    print(f"  {'KS Statistic (D)':<26} | {ks_norm_stat:>18.4f} | {ks_lnorm_stat:>18.4f}")
    print(f"  {'KS Test p-value':<26} | {ks_norm_p:>18.4f} | {ks_lnorm_p:>18.4f}")
    print("-" * 80)
    print("Calibrated Basin-Level Model Parameters (Selected: Log-Normal AR(1)):")
    print(f"  • Basin Log-Mean (mu_ln)           : {mu_log:.4f}")
    print(f"  • Basin Log-StdDev (sigma_ln)      : {sigma_log:.4f}")
    print(f"  • Implied Physical Mean            : {lnorm_mean:,.2f} TAF")
    print(f"  • Implied Physical Median          : {lnorm_median:,.2f} TAF")
    print(f"  • Coefficient of Variation (CV)    : {basin_params['cv']:.3f}")
    print(f"  • Sample Skewness (gamma)          : {sample_skew:.3f} (Right-skewed -> favors Log-Normal)")
    print(f"  • Log-Space Lag-1 Persistence (phi): {phi_log:.4f}")
    print(f"  • White-Noise Innovation (sigma_e) : {basin_params['innovation_sigma']:.4f}\n")

    return basin_params


def plot_distribution_comparison(df: pd.DataFrame, params: dict, save_path: str = "fig2_normal_vs_lognormal.png"):
    """
    Generates Figure 2: Side-by-side comparison of Normal vs. Log-Normal PDF overlaid
    on the empirical histogram, plus an Empirical CDF comparison.
    """
    y = df['Natural_Flow_TAF'].values
    x_grid = np.linspace(max(10, y.min() * 0.65), y.max() * 1.15, 400)

    pdf_norm = stats.norm.pdf(x_grid, loc=params['norm_mu'], scale=params['norm_sigma'])
    pdf_lnorm = stats.lognorm.pdf(x_grid, s=params['sigma_log'], loc=0, scale=np.exp(params['mu_log']))

    cdf_norm = stats.norm.cdf(x_grid, loc=params['norm_mu'], scale=params['norm_sigma'])
    cdf_lnorm = stats.lognorm.cdf(x_grid, s=params['sigma_log'], loc=0, scale=np.exp(params['mu_log']))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left Panel: Histogram & PDF Overlay
    ax1.hist(y, bins=11, density=True, color='#90caf9', edgecolor='#1565c0', alpha=0.65, label='Empirical Histogram')
    ax1.plot(x_grid, pdf_norm, color='#d32f2f', linestyle='--', linewidth=2.2,
             label=f"Normal PDF (AIC={params['norm_aic']:.1f})")
    ax1.plot(x_grid, pdf_lnorm, color='#1b5e20', linestyle='-', linewidth=2.5,
             label=f"Log-Normal PDF (AIC={params['lnorm_aic']:.1f})")
    ax1.axvline(params['lnorm_median'], color='#1b5e20', linestyle=':', linewidth=1.4,
                label=f"Log-Normal Median ({params['lnorm_median']:,.0f} TAF)")
    ax1.axvline(params['norm_mu'], color='#d32f2f', linestyle=':', linewidth=1.4,
                label=f"Normal Mean ({params['norm_mu']:,.0f} TAF)")

    ax1.set_title("Probability Density Function (PDF) Comparison", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Annual Natural Flow (TAF)", fontsize=10.5, fontweight='bold')
    ax1.set_ylabel("Probability Density", fontsize=10.5, fontweight='bold')
    ax1.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax1.legend(loc='upper right', fontsize=8.5)

    # Right Panel: Empirical vs. Theoretical CDF
    y_sorted = np.sort(y)
    ecdf = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

    ax2.step(y_sorted, ecdf, where='post', color='#0d47a1', linewidth=2.0, label='Empirical CDF')
    ax2.plot(x_grid, cdf_norm, color='#d32f2f', linestyle='--', linewidth=2.0,
             label=f"Normal CDF (KS D={params['ks_norm_stat']:.3f})")
    ax2.plot(x_grid, cdf_lnorm, color='#1b5e20', linestyle='-', linewidth=2.2,
             label=f"Log-Normal CDF (KS D={params['ks_lnorm_stat']:.3f})")

    ax2.set_title("Cumulative Distribution Function (CDF) Comparison", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Annual Natural Flow (TAF)", fontsize=10.5, fontweight='bold')
    ax2.set_ylabel("Cumulative Probability", fontsize=10.5, fontweight='bold')
    ax2.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
    ax2.legend(loc='lower right', fontsize=9)

    fig.suptitle("Normal vs. Log-Normal Distributional Fit for Basin Flows", fontsize=13.5, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"[Saved Chart] {save_path}")


# ==============================================================================
# STEP 3: OUT-OF-STATE DEPLETIONS SCHEDULE & ACCOUNTING TABLES
# ==============================================================================
def build_out_of_state_depletions_table(start_proj_year: int = 2026, horizon_years: int = 10) -> pd.DataFrame:
    """
    Constructs an out-of-state depletion schedule accounting for:
      1. Upstream Compact / Interstate Delivery Obligations (Fixed base + annual escalation)
      2. Out-of-State Transbasin Diversions (Municipal & Agricultural exports)
      3. Return Flow Credits (Fraction returning to mainstem before state line)
      4. Net Out-of-State Depletion (TAF) & Regime-Specific Curtailment Factors
    """
    print("=" * 80)
    print("STEP 3: OUT-OF-STATE DEPLETIONS SCHEDULE & ACCOUNTING TABLES")
    print("=" * 80)

    years = np.arange(start_proj_year, start_proj_year + horizon_years)
    t_idx = np.arange(horizon_years)

    # Realistic interstate obligations & export demands (in TAF)
    interstate_compact_base = 185.0 + 3.5 * t_idx       # Growing compact delivery schedule
    transbasin_exports = 110.0 + 4.0 * t_idx            # Out-of-state municipal/ag diversion
    evap_transit_loss = 22.0 + 0.5 * t_idx              # Reservoir & conveyance transit losses
    return_flow_credit = 0.18 * transbasin_exports      # 18% return flow credit

    gross_depletion = interstate_compact_base + transbasin_exports + evap_transit_loss
    net_depletion_median = gross_depletion - return_flow_credit

    # Hydrology-dependent depletion adjustments (shortage sharing / surplus calls):
    # - In Dry years (<= 25th pct), shortage-sharing reduces diversions by 12%
    # - In Wet years (>= 75th pct), surplus calls/spills increase out-of-state take by 8%
    net_depletion_dry = np.round(net_depletion_median * 0.88, 2)
    net_depletion_wet = np.round(net_depletion_median * 1.08, 2)

    depletion_df = pd.DataFrame({
        'Year': years,
        'Compact_Obligation_TAF': np.round(interstate_compact_base, 2),
        'Transbasin_Exports_TAF': np.round(transbasin_exports, 2),
        'Transit_Loss_TAF': np.round(evap_transit_loss, 2),
        'Return_Credit_TAF': np.round(return_flow_credit, 2),
        'Net_Depletion_Dry_TAF': net_depletion_dry,
        'Net_Depletion_Median_TAF': np.round(net_depletion_median, 2),
        'Net_Depletion_Wet_TAF': net_depletion_wet
    })

    print(f"Table 3A: {horizon_years}-Year Out-of-State Depletion Components (TAF):")
    print(depletion_df[['Year', 'Compact_Obligation_TAF', 'Transbasin_Exports_TAF',
                        'Transit_Loss_TAF', 'Return_Credit_TAF', 'Net_Depletion_Median_TAF']].to_string(index=False))
    print("-" * 80)
    print("Table 3B: Regime-Specific Net Out-of-State Depletions Applied to Projections (TAF):")
    print(depletion_df[['Year', 'Net_Depletion_Dry_TAF', 'Net_Depletion_Median_TAF', 'Net_Depletion_Wet_TAF']].to_string(index=False))
    print()

    # Export tables to CSV for downstream use
    depletion_df.to_csv("out_of_state_depletions_table.csv", index=False)
    print("[Saved Table] out_of_state_depletions_table.csv\n")

    return depletion_df


def build_depletions_table_from_history(
    df_basin: pd.DataFrame,
    oos_history: pd.DataFrame,
    start_proj_year: int,
    horizon_years: int = 10
) -> pd.DataFrame:
    """
    Builds the out-of-state depletion schedule from observed history instead of
    synthetic assumptions. Historical years are classified by statewide yield
    quartiles (Dry <= P25, Wet >= P75, else Median), and the regime-conditional
    mean of (Bear River OOS depletions + Colorado Compact cap excess) is applied
    across the projection horizon. This conditioning matters because compact cap
    excess is strongly hydrology-dependent (large in wet years, near zero in dry).
    """
    print("=" * 80)
    print("STEP 3: OUT-OF-STATE DEPLETIONS FROM OBSERVED WATER BUDGET HISTORY")
    print("=" * 80)

    merged = df_basin.merge(oos_history, on='Year')
    flow = merged['Natural_Flow_TAF']
    oos = merged['Total_OOS_Reduction_TAF']

    q25, q75 = flow.quantile([0.25, 0.75])
    d_dry = oos[flow <= q25].mean()
    d_wet = oos[flow >= q75].mean()
    d_med = oos[(flow > q25) & (flow < q75)].mean()

    years = np.arange(start_proj_year, start_proj_year + horizon_years)
    depletion_df = pd.DataFrame({
        'Year': years,
        'Bear_River_OOS_Depletion_TAF': np.round(np.full(horizon_years, merged['Bear_River_OOS_Depletion_TAF'].mean()), 2),
        'Compact_Cap_Excess_Median_TAF': np.round(np.full(horizon_years, d_med - merged['Bear_River_OOS_Depletion_TAF'].mean()), 2),
        'Net_Depletion_Dry_TAF': np.round(np.full(horizon_years, d_dry), 2),
        'Net_Depletion_Median_TAF': np.round(np.full(horizon_years, d_med), 2),
        'Net_Depletion_Wet_TAF': np.round(np.full(horizon_years, d_wet), 2)
    })

    print("Regime-Conditional Out-of-State Supply Reductions (Historical Means, TAF):")
    print(f"  • Dry years (Yield <= P25 = {q25:,.0f} TAF)   : {d_dry:,.1f} TAF")
    print(f"  • Median years (P25 < Yield < P75)         : {d_med:,.1f} TAF")
    print(f"  • Wet years (Yield >= P75 = {q75:,.0f} TAF)   : {d_wet:,.1f} TAF")
    print("-" * 80)
    print(f"Table 3: {horizon_years}-Year Projected Out-of-State Depletion Schedule (TAF):")
    print(depletion_df[['Year', 'Net_Depletion_Dry_TAF', 'Net_Depletion_Median_TAF', 'Net_Depletion_Wet_TAF']].to_string(index=False))
    print()

    depletion_df.to_csv("out_of_state_depletions_table.csv", index=False)
    print("[Saved Table] out_of_state_depletions_table.csv\n")

    return depletion_df


# ==============================================================================
# STEP 4: STOCHASTIC PROJECTION (PRE-DEPLETION VS. POST-DEPLETION)
# ==============================================================================
def run_stochastic_projection(
    df: pd.DataFrame,
    params: dict,
    depletion_df: pd.DataFrame,
    n_sims: int = 10000,
    seed: int = 101,
    save_path: str = "ten_year_projection_summary.csv"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs a Monte Carlo simulation over the depletion schedule's horizon using the
    calibrated Log-Normal AR(1) model, initialized from the final historical year.
    Computes Dry (10th-25th pct), Median (50th pct), and Wet (75th-90th pct) regimes
    both Pre-Depletion and Post-Depletion.
    """
    print("=" * 80)
    horizon = len(depletion_df)
    if horizon == 0:
        raise ValueError("The depletion schedule must contain at least one projection year.")
    expected_years = np.arange(df['Year'].iloc[-1] + 1, df['Year'].iloc[-1] + horizon + 1)
    if not np.array_equal(depletion_df['Year'].values, expected_years):
        raise ValueError("Depletion years must be consecutive and start after the last historical year.")

    print(f"{horizon}-YEAR PROJECTIONS (PRE-DEPLETION VS. POST-DEPLETION REGIMES)")
    print("=" * 80)

    np.random.seed(seed)
    proj_years = depletion_df['Year'].values

    mu_log = params['mu_log']
    sigma_log = params['sigma_log']
    phi = params['phi_log']

    # Initialize AR(1) state from the last historical observation
    last_obs_flow = df['Natural_Flow_TAF'].iloc[-1]
    z_prev = (np.log(last_obs_flow) - mu_log) / sigma_log

    # Simulate standardized AR(1) trajectories: shape (n_sims, horizon)
    z_sims = np.zeros((n_sims, horizon))
    shocks = np.random.normal(0, 1, size=(n_sims, horizon))

    for t in range(horizon):
        if t == 0:
            z_sims[:, t] = phi * z_prev + np.sqrt(1 - phi**2) * shocks[:, t]
        else:
            z_sims[:, t] = phi * z_sims[:, t - 1] + np.sqrt(1 - phi**2) * shocks[:, t]

    # Transform to physical Pre-Depletion flows (TAF)
    pre_flows = np.exp(mu_log + sigma_log * z_sims)

    # Apply state-contingent out-of-state depletions to every Monte Carlo trace
    post_flows = np.zeros_like(pre_flows)
    for t in range(horizon):
        q25_thresh = np.percentile(pre_flows[:, t], 25)
        q75_thresh = np.percentile(pre_flows[:, t], 75)

        d_dry = depletion_df['Net_Depletion_Dry_TAF'].iloc[t]
        d_med = depletion_df['Net_Depletion_Median_TAF'].iloc[t]
        d_wet = depletion_df['Net_Depletion_Wet_TAF'].iloc[t]

        depl_vec = np.where(
            pre_flows[:, t] <= q25_thresh, d_dry,
            np.where(pre_flows[:, t] >= q75_thresh, d_wet, d_med)
        )
        # Enforce physical non-negativity floor
        post_flows[:, t] = np.maximum(0.0, pre_flows[:, t] - depl_vec)

    def summarize_trajectories(sim_matrix: np.ndarray, label: str) -> pd.DataFrame:
        summary = pd.DataFrame({
            'Year': proj_years,
            'Dry_P10_TAF': np.round(np.percentile(sim_matrix, 10, axis=0), 2),
            'Dry_P25_TAF': np.round(np.percentile(sim_matrix, 25, axis=0), 2),
            'Median_P50_TAF': np.round(np.percentile(sim_matrix, 50, axis=0), 2),
            'Wet_P75_TAF': np.round(np.percentile(sim_matrix, 75, axis=0), 2),
            'Wet_P90_TAF': np.round(np.percentile(sim_matrix, 90, axis=0), 2),
            'Mean_TAF': np.round(np.mean(sim_matrix, axis=0), 2)
        })
        print(f"Table 4 ({label}): {horizon}-Year Projected Flow Regimes (TAF):")
        print(summary.to_string(index=False))
        print()
        return summary

    pre_summary = summarize_trajectories(pre_flows, "PRE-DEPLETION NATURAL FLOW")
    post_summary = summarize_trajectories(post_flows, "POST-DEPLETION IN-STATE AVAILABLE FLOW")

    # Save combined comparison table
    combined_export = pre_summary.merge(post_summary, on='Year', suffixes=('_Pre', '_Post'))
    combined_export.to_csv(save_path, index=False)
    print(f"[Saved Table] {save_path}\n")

    return pre_summary, post_summary


def run_5yr_stochastic_projection(
    df: pd.DataFrame,
    params: dict,
    depletion_df: pd.DataFrame,
    n_sims: int = 10000,
    seed: int = 101
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the original projection interface and save its five-year-named CSV."""
    return run_stochastic_projection(
        df, params, depletion_df, n_sims=n_sims, seed=seed,
        save_path="five_year_projection_summary.csv"
    )


def run_2050_stochastic_projection(
    df: pd.DataFrame,
    params: dict,
    depletion_df: pd.DataFrame,
    n_sims: int = 10000,
    seed: int = 101
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a projection ending in 2050 and save its 2050-named CSV."""
    terminal_year = int(depletion_df['Year'].iloc[-1])
    if terminal_year != 2050:
        raise ValueError("The 2050 projection schedule must end in 2050.")
    return run_stochastic_projection(
        df, params, depletion_df, n_sims=n_sims, seed=seed,
        save_path="projection_summary_through_2050.csv"
    )


def plot_pre_and_post_depletion_projections(
    df: pd.DataFrame,
    pre_summary: pd.DataFrame,
    post_summary: pd.DataFrame,
    save_path: str = "fig3_pre_vs_post_depletions_10yr.png"
):
    """
    Generates Figure 3: Two-panel comparison displaying historical flows followed by
    projected Dry (P10-P25), Median (P50), and Wet (P75-P90) regions for both
    Pre-Depletion and Post-Depletion scenarios.
    """
    # Show last 15 years of historical context for visual continuity
    hist_recent = df.tail(15)
    last_hist_year = hist_recent['Year'].iloc[-1]
    last_hist_val = hist_recent['Natural_Flow_TAF'].iloc[-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)

    panels = [
        (ax1, pre_summary, "A. Pre-Depletion Projection (Natural Basin Supply)"),
        (ax2, post_summary, "B. Post-Depletion Projection (Net In-State Supply)")
    ]

    for ax, proj_df, title in panels:
        # Bridge last historical point to year 1 of projection for seamless visual continuity
        years_bridge = np.concatenate([[last_hist_year], proj_df['Year'].values])
        p10_b = np.concatenate([[last_hist_val], proj_df['Dry_P10_TAF'].values])
        p25_b = np.concatenate([[last_hist_val], proj_df['Dry_P25_TAF'].values])
        p50_b = np.concatenate([[last_hist_val], proj_df['Median_P50_TAF'].values])
        p75_b = np.concatenate([[last_hist_val], proj_df['Wet_P75_TAF'].values])
        p90_b = np.concatenate([[last_hist_val], proj_df['Wet_P90_TAF'].values])

        # Historical line
        ax.plot(hist_recent['Year'], hist_recent['Natural_Flow_TAF'], color='#263238',
                marker='o', markersize=4, linewidth=1.6, label='Historical Flow (Recent 15 Yrs)')

        # Vertical divider marking projection start
        ax.axvline(last_hist_year, color='#455a64', linestyle='--', linewidth=1.2, alpha=0.8)

        # Wet Region (P75 to P90)
        ax.fill_between(years_bridge, p75_b, p90_b, color='#1e88e5', alpha=0.28, label='Wet Regime (P75 – P90)')
        ax.plot(years_bridge, p90_b, color='#1565c0', linestyle=':', linewidth=1.1)

        # Normal/Central Interquartile Band (P25 to P75)
        ax.fill_between(years_bridge, p25_b, p75_b, color='#66bb6a', alpha=0.22, label='Central Band (P25 – P75)')

        # Dry Region (P10 to P25)
        ax.fill_between(years_bridge, p10_b, p25_b, color='#ef5350', alpha=0.28, label='Dry Regime (P10 – P25)')
        ax.plot(years_bridge, p10_b, color='#c62828', linestyle=':', linewidth=1.1)

        # Median Trajectory (P50)
        ax.plot(years_bridge, p50_b, color='#1b5e20', marker='s', markersize=4.5,
                linewidth=2.4, label='Projected Median (P50)')

        # Annotate terminal projection values
        yr_end = proj_df['Year'].iloc[-1]
        ax.annotate(f"Wet P90: {proj_df['Wet_P90_TAF'].iloc[-1]:,.0f}",
                    xy=(yr_end, proj_df['Wet_P90_TAF'].iloc[-1]), xytext=(5, 2),
                    textcoords='offset points', fontsize=8.5, color='#0d47a1', fontweight='bold')
        ax.annotate(f"Med: {proj_df['Median_P50_TAF'].iloc[-1]:,.0f}",
                    xy=(yr_end, proj_df['Median_P50_TAF'].iloc[-1]), xytext=(5, -3),
                    textcoords='offset points', fontsize=8.5, color='#1b5e20', fontweight='bold')
        ax.annotate(f"Dry P10: {proj_df['Dry_P10_TAF'].iloc[-1]:,.0f}",
                    xy=(yr_end, proj_df['Dry_P10_TAF'].iloc[-1]), xytext=(5, -5),
                    textcoords='offset points', fontsize=8.5, color='#b71c1c', fontweight='bold')

        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel("Water Year", fontsize=10.5, fontweight='bold')
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.0f}'))
        ax.set_xlim(hist_recent['Year'].min(), yr_end + 1.8)
        ax.legend(loc='upper left', fontsize=8.3, frameon=True)

    ax1.set_ylabel("Annual Basin Volume (TAF)", fontsize=11, fontweight='bold')
    fig.suptitle(f"{len(pre_summary)}-Year Hydrologic Projections — Pre-Depletion vs. Post-Depletion Regimes",
                 fontsize=13.5, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"[Saved Chart] {save_path}")


# ==============================================================================
# MAIN EXECUTION PIPELINE
# ==============================================================================
def main():
    # 0. Load real statewide water budget data; fall back to synthetic if missing
    try:
        df_basin, oos_history = load_utah_water_budget_data("Water Budget.xlsx")
    except FileNotFoundError:
        print("[Warning] 'Water Budget.xlsx' not found - falling back to synthetic data.\n")
        df_basin, oos_history = generate_synthetic_basin_data(start_year=1975, end_year=2025, seed=42), None

    # 1. Fit OLS linear trend, pull statistical diagnostics, and compute Lag-1 autocorrelation
    ts_stats = analyze_time_series_trend(df_basin)
    plot_time_series_trend(df_basin, ts_stats, save_path="fig1_time_series_trend.png")

    # 2. Compare Normal vs. Log-Normal distributions & calibrate basin parameters
    basin_params = fit_distributions_and_basin_params(df_basin, ts_stats)
    plot_distribution_comparison(df_basin, basin_params, save_path="fig2_normal_vs_lognormal.png")

    # 3. Build Out-of-State Depletions schedule (data-driven when workbook is available)
    start_proj_year = int(df_basin['Year'].iloc[-1]) + 1
    if oos_history is not None:
        depletion_df = build_depletions_table_from_history(
            df_basin, oos_history, start_proj_year=start_proj_year, horizon_years=10
        )
    else:
        depletion_df = build_out_of_state_depletions_table(
            start_proj_year=start_proj_year, horizon_years=10
        )

    # 4. Run the existing 10-year stochastic projections
    pre_proj, post_proj = run_stochastic_projection(
        df_basin, basin_params, depletion_df, n_sims=10000, seed=101
    )
    plot_pre_and_post_depletion_projections(
        df_basin, pre_proj, post_proj, save_path="fig3_pre_vs_post_depletions_10yr.png"
    )

    # 5. Extend the projection schedule through 2050
    horizon_2050 = 2050 - int(df_basin['Year'].iloc[-1])
    if oos_history is not None:
        depletion_2050 = build_depletions_table_from_history(
            df_basin, oos_history, start_proj_year=start_proj_year,
            horizon_years=horizon_2050
        )
    else:
        depletion_2050 = build_out_of_state_depletions_table(
            start_proj_year=start_proj_year, horizon_years=horizon_2050
        )

    pre_2050, post_2050 = run_2050_stochastic_projection(
        df_basin, basin_params, depletion_2050, n_sims=10000, seed=101
    )
    plot_pre_and_post_depletion_projections(
        df_basin, pre_2050, post_2050,
        save_path="fig3_pre_vs_post_depletions_through_2050.png"
    )

    print("\nPipeline execution complete. All plots and CSV tables generated successfully.")


if __name__ == "__main__":
    main()
