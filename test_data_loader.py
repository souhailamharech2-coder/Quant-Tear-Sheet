import pandas as pd
import numpy as np
import sys
from unittest.mock import MagicMock

mock_st = MagicMock()
mock_st.error = MagicMock()

def mock_cache_data_decorator(f=None, **kwargs):
    if f is None:
        def decorator(func):
            return func
        return decorator
    else:
        return f

mock_st.cache_data = mock_cache_data_decorator
sys.modules['streamlit'] = mock_st

from data import load_data, normalize_column_name, find_column, parse_value, detect_percent_format, infer_frequency


def test_normalize_column_name():
    assert normalize_column_name('Date') == 'date'
    assert normalize_column_name('Portfolio Return') == 'portfolio_return'
    assert normalize_column_name('  benchmark_return  ') == 'benchmark_return'


def test_find_column():
    df = pd.DataFrame({'Date': [1, 2], 'Portfolio': [3, 4], 'Benchmark': [5, 6]})
    assert find_column(df, ['date']) == 'Date'
    assert find_column(df, ['portfolio_return', 'portfolio']) == 'Portfolio'
    assert find_column(df, ['benchmark_return', 'benchmark']) == 'Benchmark'
    assert find_column(df, ['nonexistent']) is None


def test_parse_value():
    assert parse_value(0.5) == 0.5
    assert parse_value('0.5') == 0.5
    assert parse_value('1.2%') == 0.012
    assert parse_value('1,234') == 1234.0
    assert pd.isna(parse_value(''))
    assert pd.isna(parse_value(np.nan))


def test_detect_percent_format():
    assert detect_percent_format(pd.Series([0.5, 1.2, 0.8])) == True
    assert detect_percent_format(pd.Series([0.005, 0.012, 0.008])) == False
    assert detect_percent_format(pd.Series([np.nan, np.nan])) == False


def test_infer_frequency():
    dates_daily = pd.date_range('2021-01-01', periods=10, freq='D')
    assert infer_frequency(dates_daily) == 'daily'

    dates_weekly = pd.date_range('2021-01-01', periods=10, freq='W')
    assert infer_frequency(dates_weekly) == 'weekly'

    dates_monthly = pd.date_range('2021-01-01', periods=10, freq='ME')
    assert infer_frequency(dates_monthly) == 'monthly'


def test_load_data_different_columns():
    df = pd.DataFrame({
        'Date': pd.date_range('2021-01-01', periods=5),
        'Portfolio': [0.01, 0.02, -0.01, 0.015, 0.005],
        'Benchmark': [0.008, 0.015, -0.008, 0.012, 0.003]
    })
    try:
        result, periods_per_year, info = load_data(df)
    except ValueError as e:
        print(f"Error: {e}")
        raise
    assert 'date' in result.columns
    assert 'portfolio_return' in result.columns
    assert 'benchmark_return' in result.columns
    assert len(result) == 5
    assert info['dropped_rows'] == 0


def test_load_data_percent_returns():
    df = pd.DataFrame({
        'date': pd.date_range('2021-01-01', periods=5),
        'portfolio_return': [1.2, 0.8, -0.5, 1.5, 0.2],
        'benchmark_return': [1.0, 0.6, -0.3, 1.2, 0.1]
    })
    result, periods_per_year, info = load_data(df, is_percent=True)
    assert result['portfolio_return'].iloc[0] == 0.012
    assert result['benchmark_return'].iloc[0] == 0.01
    assert info['detected_percent'] == True


def test_load_data_missing_values():
    df = pd.DataFrame({
        'date': pd.date_range('2021-01-01', periods=6),
        'portfolio_return': [0.01, 0.02, np.nan, 0.015, 0.005, np.nan],
        'benchmark_return': [0.008, 0.015, -0.008, 0.012, 0.003, 0.002]
    })
    result, periods_per_year, info = load_data(df)
    assert len(result) == 4
    assert info['dropped_rows'] == 2


def test_load_data_duplicate_dates():
    df = pd.DataFrame({
        'date': [pd.Timestamp('2021-01-01'), pd.Timestamp('2021-01-01'), pd.Timestamp('2021-01-02')],
        'portfolio_return': [0.01, 0.02, 0.015],
        'benchmark_return': [0.008, 0.015, 0.012]
    })
    result, periods_per_year, info = load_data(df)
    assert len(result) == 2
    assert info['dropped_rows'] == 1


if __name__ == '__main__':
    test_normalize_column_name()
    test_find_column()
    test_parse_value()
    test_detect_percent_format()
    test_infer_frequency()
    test_load_data_different_columns()
    test_load_data_percent_returns()
    test_load_data_missing_values()
    test_load_data_duplicate_dates()
    print("All tests passed!")
