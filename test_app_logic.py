import pandas as pd
import numpy as np
from data import load_data, generate_sample_data
from metrics import (
    compute_all_metrics, drawdown_details,
    rolling_sharpe, rolling_volatility, rolling_beta, rolling_correlation,
    sharpe_at_horizons, sharpe_standard_error,
    alpha_beta, r_squared, tracking_error, information_ratio,
    active_return, up_capture_ratio, down_capture_ratio
)
from factors import (
    generate_synthetic_factors, load_factor_data,
    run_capm, run_ff3, run_ff5,
    return_attribution, variance_decomposition
)
from simulation import run_monte_carlo, stress_test
from plots import (
    equity_curve, return_histogram, monthly_returns_heatmap,
    underwater_chart, rolling_metrics_plot,
    scatter_with_regression, rolling_excess_return,
    factor_loadings_bar, monte_carlo_fan_chart
)

# Test with sample data
print("Testing with sample data...")
df = generate_sample_data(freq='daily')
df, periods_per_year, info = load_data(df, 'daily')

dates = df['date']
portfolio_returns = df['portfolio_return']
benchmark_returns = df['benchmark_return']

rf = 0.02
mar = 0.0
rolling_window = 126
confidence = 0.95

# Tab 1: Overview
print("Tab 1: Overview")
portfolio_metrics = compute_all_metrics(portfolio_returns, rf, mar, periods_per_year, confidence)
benchmark_metrics = compute_all_metrics(benchmark_returns, rf, mar, periods_per_year, confidence)
print("  Metrics computed")

equity_curve(df, False)
print("  Equity curve OK")

return_histogram(portfolio_returns, confidence)
print("  Return histogram OK")

monthly_returns_heatmap(portfolio_returns, dates)
print("  Monthly heatmap OK")

# Tab 2: Drawdowns
print("Tab 2: Drawdowns")
underwater_chart(portfolio_returns, dates)
print("  Underwater chart OK")

dd_details = drawdown_details(portfolio_returns, dates, top_n=5)
print(f"  Drawdown details: {len(dd_details)} drawdowns found")

# Tab 3: Rolling
print("Tab 3: Rolling")
rolling_sharpe_port = rolling_sharpe(portfolio_returns, rf, rolling_window, periods_per_year)
rolling_vol_port = rolling_volatility(portfolio_returns, rolling_window, periods_per_year)
rolling_beta_port = rolling_beta(portfolio_returns, benchmark_returns, rolling_window)
rolling_corr_port = rolling_correlation(portfolio_returns, benchmark_returns, rolling_window)
print("  Rolling metrics computed")

rolling_data = {
    'sharpe': rolling_sharpe_port,
    'volatility': rolling_vol_port,
    'beta': rolling_beta_port,
    'correlation': rolling_corr_port
}
rolling_metrics_plot(rolling_data, dates)
print("  Rolling plot OK")

sharpe_horizons = sharpe_at_horizons(portfolio_returns, dates, rf, periods_per_year)
print("  Sharpe horizons OK")

se = sharpe_standard_error(portfolio_returns, rf, periods_per_year)
print("  Sharpe SE OK")

# Tab 4: Benchmark
print("Tab 4: Benchmark")
alpha, beta = alpha_beta(portfolio_returns, benchmark_returns, rf, periods_per_year)
r2 = r_squared(portfolio_returns, benchmark_returns)
te = tracking_error(portfolio_returns, benchmark_returns, periods_per_year)
ir = information_ratio(portfolio_returns, benchmark_returns, periods_per_year)
ar = active_return(portfolio_returns, benchmark_returns, periods_per_year)
up_cap = up_capture_ratio(portfolio_returns, benchmark_returns)
down_cap = down_capture_ratio(portfolio_returns, benchmark_returns)
print("  Benchmark metrics computed")

scatter_with_regression(portfolio_returns, benchmark_returns)
print("  Scatter plot OK")

rolling_excess_return(portfolio_returns, benchmark_returns, dates, rolling_window)
print("  Rolling excess return OK")

# Tab 5: Factors
print("Tab 5: Factors")
factor_df = generate_synthetic_factors(dates, benchmark_returns)
print("  Synthetic factors generated")

capm_results = run_capm(portfolio_returns, benchmark_returns, rf, periods_per_year)
print("  CAPM OK")

ff3_results = run_ff3(portfolio_returns, factor_df, rf, periods_per_year)
print("  FF3 OK")

ff5_results = run_ff5(portfolio_returns, factor_df, rf, periods_per_year)
print("  FF5 OK")

factor_loadings_bar(capm_results)
print("  Factor loadings bar OK")

return_attribution(portfolio_returns, factor_df, rf, periods_per_year, capm_results)
print("  Return attribution OK")

variance_decomposition(capm_results)
print("  Variance decomposition OK")

# Tab 6: Forward Risk
print("Tab 6: Forward Risk")
mc_results = run_monte_carlo(portfolio_returns, n_sims=100, n_periods=periods_per_year)
print("  Monte Carlo OK")

monte_carlo_fan_chart(mc_results['bootstrap']['percentiles'], periods_per_year)
print("  Fan chart OK")

alpha, beta = alpha_beta(portfolio_returns, benchmark_returns, rf, periods_per_year)
benchmark_shocks = {
    'Market -10%': -0.10,
    'Market -20%': -0.20,
}
stress_results = stress_test(beta, benchmark_shocks)
print("  Stress test OK")

print("\nAll tabs tested successfully!")
