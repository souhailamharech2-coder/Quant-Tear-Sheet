import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Tuple


def cumulative_return(returns: pd.Series) -> float:
    return (1 + returns).prod() - 1


def cagr(returns: pd.Series, periods_per_year: int) -> float:
    n_years = len(returns) / periods_per_year
    total_return = cumulative_return(returns)
    return (1 + total_return) ** (1 / n_years) - 1


def annualized_volatility(returns: pd.Series, periods_per_year: int) -> float:
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns: pd.Series, rf: float, periods_per_year: int) -> float:
    excess_returns = returns - rf / periods_per_year
    if excess_returns.std() == 0:
        return 0
    return (excess_returns.mean() / excess_returns.std()) * np.sqrt(periods_per_year)


def downside_deviation(returns: pd.Series, mar: float, periods_per_year: int) -> float:
    excess_returns = returns - mar / periods_per_year
    downside_returns = excess_returns[excess_returns < 0]
    if len(downside_returns) == 0:
        return 0
    return downside_returns.std() * np.sqrt(periods_per_year)


def sortino_ratio(returns: pd.Series, rf: float, mar: float, periods_per_year: int) -> float:
    excess_returns = returns - rf / periods_per_year
    dd = downside_deviation(returns, mar, periods_per_year)
    if dd == 0:
        return 0
    return excess_returns.mean() / dd


def calmar_ratio(returns: pd.Series, periods_per_year: int) -> float:
    max_dd = max_drawdown(returns)
    if abs(max_dd) == 0:
        return 0
    return cagr(returns, periods_per_year) / abs(max_dd)


def max_drawdown(returns: pd.Series) -> float:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    return drawdown.min()


def average_drawdown(returns: pd.Series) -> float:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    return drawdown[drawdown < 0].mean()


def max_drawdown_duration(returns: pd.Series) -> int:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()

    is_drawdown = cumulative < running_max

    drawdown_starts = is_drawdown & ~is_drawdown.shift(1).fillna(False)
    drawdown_ends = ~is_drawdown & is_drawdown.shift(1).fillna(False)

    durations = []
    in_drawdown = False
    start_idx = 0

    for i, (dd_start, dd_end) in enumerate(zip(drawdown_starts, drawdown_ends)):
        if dd_start:
            in_drawdown = True
            start_idx = i
        if dd_end and in_drawdown:
            durations.append(i - start_idx)
            in_drawdown = False

    if in_drawdown:
        durations.append(len(returns) - start_idx)

    return max(durations) if durations else 0


def skewness(returns: pd.Series) -> float:
    return returns.skew()


def excess_kurtosis(returns: pd.Series) -> float:
    return returns.kurtosis()


def best_period(returns: pd.Series) -> float:
    return returns.max()


def worst_period(returns: pd.Series) -> float:
    return returns.min()


def positive_periods_ratio(returns: pd.Series) -> float:
    return (returns > 0).mean()


def win_loss_ratio(returns: pd.Series) -> float:
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    if len(wins) == 0 or len(losses) == 0:
        return 0
    return wins.mean() / abs(losses.mean())


def historical_var(returns: pd.Series, confidence: float) -> float:
    return returns.quantile(1 - confidence)


def historical_cvar(returns: pd.Series, confidence: float) -> float:
    var = historical_var(returns, confidence)
    return returns[returns <= var].mean()


def parametric_var(returns: pd.Series, confidence: float) -> float:
    mean = returns.mean()
    std = returns.std()
    z = stats.norm.ppf(1 - confidence)
    return mean + z * std


def drawdown_details(returns: pd.Series, dates: pd.Series, top_n: int = 5) -> pd.DataFrame:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max

    is_drawdown = drawdown < 0

    drawdowns = []
    in_drawdown = False
    start_idx = 0
    trough_idx = 0
    trough_val = 0

    for i in range(len(returns)):
        if is_drawdown.iloc[i] and not in_drawdown:
            in_drawdown = True
            start_idx = i
            trough_idx = i
            trough_val = drawdown.iloc[i]
        elif is_drawdown.iloc[i] and in_drawdown:
            if drawdown.iloc[i] < trough_val:
                trough_idx = i
                trough_val = drawdown.iloc[i]
        elif not is_drawdown.iloc[i] and in_drawdown:
            in_drawdown = False
            drawdowns.append({
                'peak_date': dates.iloc[start_idx],
                'trough_date': dates.iloc[trough_idx],
                'recovery_date': dates.iloc[i],
                'depth': trough_val,
                'duration': trough_idx - start_idx,
                'time_to_recover': i - trough_idx
            })

    if in_drawdown:
        drawdowns.append({
            'peak_date': dates.iloc[start_idx],
            'trough_date': dates.iloc[trough_idx],
            'recovery_date': None,
            'depth': trough_val,
            'duration': trough_idx - start_idx,
            'time_to_recover': None
        })

    df = pd.DataFrame(drawdowns)
    if len(df) > 0:
        df = df.sort_values('depth').head(top_n).reset_index(drop=True)

    return df


def rolling_sharpe(returns: pd.Series, rf: float, window: int,
                   periods_per_year: int) -> pd.Series:
    excess_returns = returns - rf / periods_per_year
    rolling_mean = excess_returns.rolling(window).mean()
    rolling_std = excess_returns.rolling(window).std()
    return (rolling_mean / rolling_std) * np.sqrt(periods_per_year)


def rolling_volatility(returns: pd.Series, window: int,
                        periods_per_year: int) -> pd.Series:
    return returns.rolling(window).std() * np.sqrt(periods_per_year)


def rolling_beta(returns: pd.Series, benchmark_returns: pd.Series,
                 window: int) -> pd.Series:
    rolling_cov = returns.rolling(window).cov(benchmark_returns)
    rolling_var_bench = benchmark_returns.rolling(window).var()
    return rolling_cov / rolling_var_bench


def rolling_correlation(returns: pd.Series, benchmark_returns: pd.Series,
                        window: int) -> pd.Series:
    return returns.rolling(window).corr(benchmark_returns)


def sharpe_at_horizons(returns: pd.Series, dates: pd.Series, rf: float,
                       periods_per_year: int) -> Dict[str, float]:
    excess_returns = returns - rf / periods_per_year

    sharpe_daily = (excess_returns.mean() / excess_returns.std()) * np.sqrt(periods_per_year)

    if periods_per_year == 252:
        df = pd.DataFrame({'date': dates, 'return': returns})
        df = df.set_index('date')
        weekly_returns = df['return'].resample('W').sum()
        weekly_rf = rf / 52
        weekly_excess = weekly_returns - weekly_rf
        sharpe_weekly = (weekly_excess.mean() / weekly_excess.std()) * np.sqrt(52)
    else:
        sharpe_weekly = sharpe_daily

    if periods_per_year == 252:
        monthly_returns = df['return'].resample('ME').sum()
        monthly_rf = rf / 12
        monthly_excess = monthly_returns - monthly_rf
        sharpe_monthly = (monthly_excess.mean() / monthly_excess.std()) * np.sqrt(12)
    else:
        sharpe_monthly = sharpe_daily

    return {
        'daily': sharpe_daily,
        'weekly': sharpe_weekly,
        'monthly': sharpe_monthly,
        'annualized': sharpe_daily
    }


def sharpe_standard_error(returns: pd.Series, rf: float,
                          periods_per_year: int) -> float:
    excess_returns = returns - rf / periods_per_year
    sr = sharpe_ratio(returns, rf, periods_per_year) / np.sqrt(periods_per_year)
    skew = excess_returns.skew()
    kurt = excess_returns.kurtosis()
    n = len(excess_returns)

    se = np.sqrt((1 + 0.5 * sr**2 - skew * sr / 6 + (kurt / 24) * (1 + 5/4 * sr**2)) / n)
    return se * np.sqrt(periods_per_year)


def alpha_beta(returns: pd.Series, benchmark_returns: pd.Series,
               rf: float, periods_per_year: int) -> Tuple[float, float]:
    excess_returns = returns - rf / periods_per_year
    excess_benchmark = benchmark_returns - rf / periods_per_year

    cov = np.cov(excess_returns, excess_benchmark)[0, 1]
    var_bench = np.var(excess_benchmark)

    beta = cov / var_bench
    alpha = excess_returns.mean() - beta * excess_benchmark.mean()

    alpha_annual = alpha * periods_per_year

    return alpha_annual, beta


def r_squared(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    corr = returns.corr(benchmark_returns)
    return corr ** 2


def tracking_error(returns: pd.Series, benchmark_returns: pd.Series,
                   periods_per_year: int) -> float:
    active_returns = returns - benchmark_returns
    return active_returns.std() * np.sqrt(periods_per_year)


def information_ratio(returns: pd.Series, benchmark_returns: pd.Series,
                      periods_per_year: int) -> float:
    active_returns = returns - benchmark_returns
    if active_returns.std() == 0:
        return 0
    return (active_returns.mean() / active_returns.std()) * np.sqrt(periods_per_year)


def active_return(returns: pd.Series, benchmark_returns: pd.Series,
                  periods_per_year: int) -> float:
    active_returns = returns - benchmark_returns
    return active_returns.mean() * periods_per_year


def up_capture_ratio(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    up_periods = benchmark_returns > 0
    if up_periods.sum() == 0:
        return 0
    portfolio_up = returns[up_periods].mean()
    benchmark_up = benchmark_returns[up_periods].mean()
    if benchmark_up == 0:
        return 0
    return portfolio_up / benchmark_up


def down_capture_ratio(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    down_periods = benchmark_returns < 0
    if down_periods.sum() == 0:
        return 0
    portfolio_down = returns[down_periods].mean()
    benchmark_down = benchmark_returns[down_periods].mean()
    if benchmark_down == 0:
        return 0
    return portfolio_down / benchmark_down


def compute_all_metrics(returns: pd.Series, rf: float, mar: float,
                        periods_per_year: int, confidence: float) -> Dict[str, float]:
    return {
        'cumulative_return': cumulative_return(returns),
        'cagr': cagr(returns, periods_per_year),
        'annualized_volatility': annualized_volatility(returns, periods_per_year),
        'sharpe_ratio': sharpe_ratio(returns, rf, periods_per_year),
        'sortino_ratio': sortino_ratio(returns, rf, mar, periods_per_year),
        'calmar_ratio': calmar_ratio(returns, periods_per_year),
        'max_drawdown': max_drawdown(returns),
        'average_drawdown': average_drawdown(returns),
        'max_drawdown_duration': max_drawdown_duration(returns),
        'skewness': skewness(returns),
        'excess_kurtosis': excess_kurtosis(returns),
        'best_period': best_period(returns),
        'worst_period': worst_period(returns),
        'positive_periods_ratio': positive_periods_ratio(returns),
        'win_loss_ratio': win_loss_ratio(returns),
        'historical_var': historical_var(returns, confidence),
        'historical_cvar': historical_cvar(returns, confidence),
        'parametric_var': parametric_var(returns, confidence),
    }
