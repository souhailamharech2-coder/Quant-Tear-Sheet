import pandas as pd
import numpy as np
from metrics import sharpe_ratio, max_drawdown, alpha_beta
from plots import monthly_returns_heatmap


def test_sharpe_ratio():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03])
    rf = 0.0
    periods_per_year = 252

    result = sharpe_ratio(returns, rf, periods_per_year)

    mean = returns.mean()
    std = returns.std()
    sharpe_daily = mean / std
    sharpe_annual = sharpe_daily * np.sqrt(periods_per_year)

    assert abs(result - sharpe_annual) < 0.01


def test_max_drawdown():
    returns = pd.Series([0.1, 0.1, -0.2, 0.1, 0.1])
    result = max_drawdown(returns)

    assert abs(result - (-0.2)) < 0.01


def test_alpha_beta():
    portfolio_returns = pd.Series([0.02, 0.03, -0.01, 0.04])
    benchmark_returns = pd.Series([0.01, 0.02, 0.00, 0.03])
    rf = 0.0
    periods_per_year = 252

    alpha, beta = alpha_beta(portfolio_returns, benchmark_returns, rf, periods_per_year)

    excess_portfolio = portfolio_returns - rf / periods_per_year
    excess_benchmark = benchmark_returns - rf / periods_per_year

    cov = np.cov(excess_portfolio, excess_benchmark)[0, 1]
    var_bench = np.var(excess_benchmark)
    beta_manual = cov / var_bench
    alpha_manual = excess_portfolio.mean() - beta_manual * excess_benchmark.mean()
    alpha_annual = alpha_manual * periods_per_year

    assert abs(beta - beta_manual) < 0.01
    assert abs(alpha - alpha_annual) < 0.01


def test_monthly_heatmap_formatting():
    dates = pd.date_range('2021-01-01', periods=100, freq='D')
    returns = pd.Series(np.random.randn(100) * 0.01, index=range(100))

    fig = monthly_returns_heatmap(returns, dates)
    assert fig is not None


if __name__ == "__main__":
    test_sharpe_ratio()
    test_max_drawdown()
    test_alpha_beta()
    test_monthly_heatmap_formatting()
    print("All tests passed!")
