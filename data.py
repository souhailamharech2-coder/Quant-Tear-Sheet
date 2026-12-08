import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict
import streamlit as st


def normalize_column_name(col: str) -> str:
    return col.strip().lower().replace(' ', '_')


def find_column(df: pd.DataFrame, aliases: list) -> Optional[str]:
    for alias in aliases:
        normalized = normalize_column_name(alias)
        for col in df.columns:
            if normalize_column_name(col) == normalized:
                return col
    return None


def parse_value(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        val = val.strip()
        if val == '':
            return np.nan
        val = val.replace(',', '')
        if val.endswith('%'):
            return float(val.rstrip('%')) / 100
        return float(val)
    return float(val)


def has_percent_sign(series: pd.Series) -> bool:
    for val in series:
        if isinstance(val, str) and '%' in val:
            return True
    return False


def detect_percent_format(series: pd.Series) -> bool:
    clean = series.dropna()
    if len(clean) == 0:
        return False
    median_abs = clean.abs().median()
    return median_abs > 0.5


def infer_frequency(dates: pd.Series) -> str:
    if len(dates) < 2:
        return 'daily'
    dates = dates.sort_values()
    median_gap = dates.diff().median().days
    if median_gap <= 2:
        return 'daily'
    elif median_gap <= 9:
        return 'weekly'
    else:
        return 'monthly'


def convert_prices_to_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().fillna(0)


def load_data(
    df: pd.DataFrame,
    freq: Optional[str] = None,
    is_percent: Optional[bool] = None,
    convert_prices: bool = False
) -> Tuple[pd.DataFrame, int, Dict]:
    df = df.copy()

    date_aliases = ['date', 'Date', 'datetime', 'timestamp', 'time']
    portfolio_aliases = ['portfolio_return', 'portfolio', 'returns', 'strategy', 'portfolio_return']
    benchmark_aliases = ['benchmark_return', 'benchmark', 'spy', 'sp500', 'benchmark_return']

    date_col = find_column(df, date_aliases)
    portfolio_col = find_column(df, portfolio_aliases)
    benchmark_col = find_column(df, benchmark_aliases)

    missing = []
    if not date_col:
        missing.append('date')
    if not portfolio_col:
        missing.append('portfolio_return')
    if not benchmark_col:
        missing.append('benchmark_return')

    if missing:
        st.error(f"Required columns not found. Missing: {', '.join(missing)}")
        st.error(f"Columns found: {', '.join(df.columns)}")
        st.error("Expected column names (case-insensitive): date, portfolio_return, benchmark_return")
        raise ValueError(f"Missing columns: {missing}")

    df['date'] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=['date'])

    portfolio_has_percent = has_percent_sign(df[portfolio_col])
    benchmark_has_percent = has_percent_sign(df[benchmark_col])

    for col in [portfolio_col, benchmark_col]:
        df[col] = df[col].apply(parse_value)

    original_rows = len(df)
    df = df.dropna(subset=[portfolio_col, benchmark_col])
    dropped_rows = original_rows - len(df)

    df = df.sort_values('date').reset_index(drop=True)

    duplicate_dates = df.duplicated(subset=['date'], keep='first')
    if duplicate_dates.any():
        dropped_dupes = duplicate_dates.sum()
        df = df[~duplicate_dates].reset_index(drop=True)
        dropped_rows += dropped_dupes

    if convert_prices:
        df[portfolio_col] = convert_prices_to_returns(df[portfolio_col])
        df[benchmark_col] = convert_prices_to_returns(df[benchmark_col])

    if is_percent is None:
        portfolio_is_percent = detect_percent_format(df[portfolio_col])
        benchmark_is_percent = detect_percent_format(df[benchmark_col])
        is_percent = portfolio_is_percent or benchmark_is_percent
    else:
        portfolio_is_percent = is_percent
        benchmark_is_percent = is_percent

    if is_percent:
        if not portfolio_has_percent:
            df[portfolio_col] = df[portfolio_col] / 100
        if not benchmark_has_percent:
            df[benchmark_col] = df[benchmark_col] / 100

    inferred_freq = infer_frequency(df['date'])
    if freq is None:
        freq = inferred_freq

    periods_per_year = {'daily': 252, 'weekly': 52, 'monthly': 12}[freq]

    info = {
        'dropped_rows': dropped_rows,
        'inferred_freq': inferred_freq,
        'detected_percent': is_percent,
        'source_file': None
    }

    df = df.rename(columns={
        portfolio_col: 'portfolio_return',
        benchmark_col: 'benchmark_return'
    })

    df = df[['date', 'portfolio_return', 'benchmark_return']]

    return df, periods_per_year, info


def generate_sample_data(n_years: int = 5, freq: str = 'daily') -> pd.DataFrame:
    periods_per_year = {'daily': 252, 'weekly': 52, 'monthly': 12}[freq]
    n_periods = n_years * periods_per_year

    np.random.seed(42)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n_periods, freq='D')

    benchmark_mean = 0.0004
    benchmark_vol = 0.01
    benchmark_returns = np.random.normal(benchmark_mean, benchmark_vol, n_periods)

    cluster_start = int(n_periods * 0.5)
    cluster_end = int(n_periods * 0.7)
    benchmark_returns[cluster_start:cluster_end] *= 2.5
    benchmark_returns[cluster_start:cluster_end] -= 0.005

    beta = 0.8
    alpha = 0.0001
    idio_vol = 0.008
    portfolio_returns = (beta * benchmark_returns +
                         alpha +
                         np.random.normal(0, idio_vol, n_periods))

    df = pd.DataFrame({
        'date': dates,
        'portfolio_return': portfolio_returns,
        'benchmark_return': benchmark_returns
    })

    return df
