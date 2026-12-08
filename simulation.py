import pandas as pd
import numpy as np
from typing import Dict, Tuple


def bootstrap_simulation(returns: pd.Series, n_sims: int = 1000,
                        n_periods: int = 252) -> np.ndarray:
    simulated_paths = np.zeros((n_sims, n_periods))

    for i in range(n_sims):
        sampled_returns = np.random.choice(returns, size=n_periods, replace=True)
        simulated_paths[i, :] = (1 + sampled_returns).cumprod()

    return simulated_paths


def parametric_simulation(returns: pd.Series, n_sims: int = 1000,
                          n_periods: int = 252) -> np.ndarray:
    mean = returns.mean()
    std = returns.std()

    simulated_paths = np.zeros((n_sims, n_periods))

    for i in range(n_sims):
        sampled_returns = np.random.normal(mean, std, size=n_periods)
        simulated_paths[i, :] = (1 + sampled_returns).cumprod()

    return simulated_paths


def compute_percentiles(simulated_paths: np.ndarray) -> Dict[str, np.ndarray]:
    percentiles = {
        'p5': np.percentile(simulated_paths, 5, axis=0),
        'p25': np.percentile(simulated_paths, 25, axis=0),
        'p50': np.percentile(simulated_paths, 50, axis=0),
        'p75': np.percentile(simulated_paths, 75, axis=0),
        'p95': np.percentile(simulated_paths, 95, axis=0)
    }
    return percentiles


def probability_of_loss(simulated_paths: np.ndarray) -> float:
    final_values = simulated_paths[:, -1]
    return (final_values < 1.0).mean()


def expected_max_drawdown(simulated_paths: np.ndarray) -> float:
    max_drawdowns = []

    for i in range(simulated_paths.shape[0]):
        path = simulated_paths[i, :]
        running_max = np.maximum.accumulate(path)
        drawdown = (path - running_max) / running_max
        max_drawdowns.append(drawdown.min())

    return np.mean(max_drawdowns)


def stress_test(beta: float, benchmark_shocks: Dict[str, float]) -> pd.DataFrame:
    results = []

    for scenario, bench_shock in benchmark_shocks.items():
        portfolio_impact = beta * bench_shock
        results.append({
            'scenario': scenario,
            'benchmark_shock': bench_shock,
            'estimated_portfolio_impact': portfolio_impact
        })

    return pd.DataFrame(results)


def run_monte_carlo(returns: pd.Series, n_sims: int = 1000,
                    n_periods: int = 252) -> Dict:
    bootstrap_paths = bootstrap_simulation(returns, n_sims, n_periods)
    parametric_paths = parametric_simulation(returns, n_sims, n_periods)

    bootstrap_percentiles = compute_percentiles(bootstrap_paths)
    parametric_percentiles = compute_percentiles(parametric_paths)

    bootstrap_prob_loss = probability_of_loss(bootstrap_paths)
    parametric_prob_loss = probability_of_loss(parametric_paths)

    bootstrap_exp_max_dd = expected_max_drawdown(bootstrap_paths)
    parametric_exp_max_dd = expected_max_drawdown(parametric_paths)

    return {
        'bootstrap': {
            'percentiles': bootstrap_percentiles,
            'probability_of_loss': bootstrap_prob_loss,
            'expected_max_drawdown': bootstrap_exp_max_dd
        },
        'parametric': {
            'percentiles': parametric_percentiles,
            'probability_of_loss': parametric_prob_loss,
            'expected_max_drawdown': parametric_exp_max_dd
        },
        'n_periods': n_periods
    }
