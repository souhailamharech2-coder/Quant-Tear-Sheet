import streamlit as st
import pandas as pd
import numpy as np
import hashlib
from io import BytesIO

from data import load_data
from metrics import (
    compute_all_metrics, drawdown_details,
    rolling_sharpe, rolling_volatility, rolling_beta, rolling_correlation,
    sharpe_at_horizons, sharpe_standard_error,
    alpha_beta, r_squared, tracking_error, information_ratio,
    active_return, up_capture_ratio, down_capture_ratio
)
from factors import (
    load_factor_data,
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


st.set_page_config(page_title="Quant Tear Sheet", layout="wide")

st.title("Quant Tear Sheet Dashboard")

if 'uploader_n' not in st.session_state:
    st.session_state.uploader_n = 0
if 'file_id' not in st.session_state:
    st.session_state.file_id = None

st.sidebar.header("Inputs")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV (columns: date, portfolio_return, benchmark_return)",
    type=['csv'],
    key=f"uploader_{st.session_state.uploader_n}"
)

clear_data = st.sidebar.button("Clear data")

if clear_data:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.cache_data.clear()
    st.session_state.uploader_n += 1
    st.rerun()

if not uploaded_file:
    st.info("Upload a CSV to begin")
    st.stop()

raw = uploaded_file.getvalue()
file_id = hashlib.md5(raw).hexdigest()

if st.session_state.file_id != file_id:
    for key in list(st.session_state.keys()):
        if key != 'uploader_n':
            del st.session_state[key]
    st.cache_data.clear()
    st.session_state.file_id = file_id
    st.session_state.file_name = uploaded_file.name

st.sidebar.subheader("Data Options")
is_percent = st.sidebar.toggle("Returns are in percent (e.g., 1.2% not 0.012)", value=False)
convert_prices = st.sidebar.toggle("Convert prices to returns", value=False)

raw_df = pd.read_csv(BytesIO(raw))

try:
    df, periods_per_year, info = load_data(raw_df, is_percent=is_percent, convert_prices=convert_prices)
except ValueError as e:
    st.error(f"Error loading data: {e}")
    st.stop()

if info['dropped_rows'] > 0:
    st.sidebar.warning(f"Dropped {info['dropped_rows']} rows (NaNs/duplicates)")
if info['detected_percent'] and not is_percent:
    st.sidebar.warning("Detected percent format but not converted - use toggle above")
st.sidebar.success(f"Data loaded: {len(df)} rows")

freq_options = ['daily', 'weekly', 'monthly']
default_freq_idx = freq_options.index(info['inferred_freq']) if info['inferred_freq'] in freq_options else 0
freq = st.sidebar.selectbox("Data frequency", freq_options, index=default_freq_idx)
periods_per_year = {'daily': 252, 'weekly': 52, 'monthly': 12}[freq]

source_text = f"Source: {st.session_state.file_name}, {len(df):,} rows, {df['date'].min().date()} to {df['date'].max().date()}"
st.info(source_text)

st.sidebar.subheader("Risk Parameters")
rf = st.sidebar.number_input("Risk-free rate (annual)", value=0.02, step=0.01)
mar = st.sidebar.number_input("Minimum acceptable return (annual)", value=0.0, step=0.01)
rolling_window = st.sidebar.slider("Rolling window (periods)", min_value=20, max_value=252, value=126)
confidence = st.sidebar.slider("VaR confidence level", min_value=0.90, max_value=0.99, value=0.95, step=0.01)

rolling_window = min(rolling_window, len(df) - 1)

dates = df['date']
portfolio_returns = df['portfolio_return']
benchmark_returns = df['benchmark_return']

portfolio_metrics = compute_all_metrics(portfolio_returns, rf, mar, periods_per_year, confidence)
benchmark_metrics = compute_all_metrics(benchmark_returns, rf, mar, periods_per_year, confidence)

factor_uploaded = st.sidebar.file_uploader("Upload factor data (optional)", type=['csv'])
factor_df = None

if factor_uploaded:
    raw_factor_df = pd.read_csv(factor_uploaded)
    factor_df = load_factor_data(raw_factor_df, dates)
    overlap = len(factor_df.dropna())
    total = len(dates)
    if overlap < total * 0.8:
        st.sidebar.warning(f"Factor data overlap: {overlap}/{total} dates ({overlap/total:.1%})")
    else:
        st.sidebar.success(f"Factor data loaded: {overlap}/{total} dates")

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Overview", "Drawdowns", "Rolling", "Benchmark", "Factors", "Forward Risk"]
)

# Tab 1: Overview
with tab1:
    st.header("Performance Metrics")

    # Metrics cards
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Portfolio CAGR", f"{portfolio_metrics['cagr']:.2%}")
        st.metric("Portfolio Sharpe", f"{portfolio_metrics['sharpe_ratio']:.2f}")
        st.metric("Portfolio Sortino", f"{portfolio_metrics['sortino_ratio']:.2f}")

    with col2:
        st.metric("Benchmark CAGR", f"{benchmark_metrics['cagr']:.2%}")
        st.metric("Benchmark Sharpe", f"{benchmark_metrics['sharpe_ratio']:.2f}")
        st.metric("Benchmark Sortino", f"{benchmark_metrics['sortino_ratio']:.2f}")

    with col3:
        st.metric("Portfolio Max DD", f"{portfolio_metrics['max_drawdown']:.2%}")
        st.metric("Benchmark Max DD", f"{benchmark_metrics['max_drawdown']:.2%}")
        st.metric("Portfolio Calmar", f"{portfolio_metrics['calmar_ratio']:.2f}")

    # Detailed metrics table
    st.subheader("Detailed Metrics")
    metrics_df = pd.DataFrame({
        'Metric': portfolio_metrics.keys(),
        'Portfolio': portfolio_metrics.values(),
        'Benchmark': benchmark_metrics.values()
    })
    st.dataframe(metrics_df, width='stretch')

    # Equity curve
    st.subheader("Equity Curve")
    log_scale = st.checkbox("Log scale", value=False)
    st.plotly_chart(equity_curve(df, log_scale), width='stretch')

    # Return histogram
    st.subheader("Return Distribution")
    st.plotly_chart(return_histogram(portfolio_returns, confidence), width='stretch')

    # Monthly heatmap
    st.subheader("Monthly Returns Heatmap")
    st.plotly_chart(monthly_returns_heatmap(portfolio_returns, dates), width='stretch')

# Tab 2: Drawdowns
with tab2:
    st.header("Drawdown Analysis")

    # Underwater chart
    st.subheader("Underwater Chart")
    st.plotly_chart(underwater_chart(portfolio_returns, dates), width='stretch')

    # Drawdown details table
    st.subheader("Top 5 Drawdowns")
    dd_details = drawdown_details(portfolio_returns, dates, top_n=5)
    st.dataframe(dd_details, width='stretch')

# Tab 3: Rolling
with tab3:
    st.header("Rolling Metrics")

    # Compute rolling metrics
    rolling_sharpe_port = rolling_sharpe(portfolio_returns, rf, rolling_window, periods_per_year)
    rolling_vol_port = rolling_volatility(portfolio_returns, rolling_window, periods_per_year)
    rolling_beta_port = rolling_beta(portfolio_returns, benchmark_returns, rolling_window)
    rolling_corr_port = rolling_correlation(portfolio_returns, benchmark_returns, rolling_window)

    rolling_data = {
        'sharpe': rolling_sharpe_port,
        'volatility': rolling_vol_port,
        'beta': rolling_beta_port,
        'correlation': rolling_corr_port
    }

    st.plotly_chart(rolling_metrics_plot(rolling_data, dates), width='stretch')

    # Sharpe at different horizons
    st.subheader("Sharpe at Different Horizons")
    sharpe_horizons = sharpe_at_horizons(portfolio_returns, dates, rf, periods_per_year)
    st.json(sharpe_horizons)

    st.info("Sharpe ratios differ across time scales due to information compression, not simple sqrt scaling. "
            "Returns are not i.i.d. - they have volatility clustering and autocorrelation.")

    # Sharpe standard error
    st.subheader("Sharpe Standard Error")
    se = sharpe_standard_error(portfolio_returns, rf, periods_per_year)
    st.metric("Standard Error", f"{se:.3f}")
    st.info(f"95% confidence interval for Sharpe: "
            f"{portfolio_metrics['sharpe_ratio'] - 1.96*se:.2f} to "
            f"{portfolio_metrics['sharpe_ratio'] + 1.96*se:.2f}")

# Tab 4: Benchmark
with tab4:
    st.header("Benchmark-Relative Performance")

    # CAPM metrics
    alpha, beta = alpha_beta(portfolio_returns, benchmark_returns, rf, periods_per_year)
    r2 = r_squared(portfolio_returns, benchmark_returns)
    te = tracking_error(portfolio_returns, benchmark_returns, periods_per_year)
    ir = information_ratio(portfolio_returns, benchmark_returns, periods_per_year)
    ar = active_return(portfolio_returns, benchmark_returns, periods_per_year)
    up_cap = up_capture_ratio(portfolio_returns, benchmark_returns)
    down_cap = down_capture_ratio(portfolio_returns, benchmark_returns)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Alpha (annualized)", f"{alpha:.2%}")
        st.metric("Beta", f"{beta:.2f}")
        st.metric("R-squared", f"{r2:.3f}")

    with col2:
        st.metric("Tracking Error", f"{te:.2%}")
        st.metric("Information Ratio", f"{ir:.2f}")
        st.metric("Active Return", f"{ar:.2%}")

    st.metric("Up-Capture Ratio", f"{up_cap:.2%}")
    st.metric("Down-Capture Ratio", f"{down_cap:.2%}")

    # Scatter plot
    st.subheader("Portfolio vs Benchmark Returns")
    st.plotly_chart(scatter_with_regression(portfolio_returns, benchmark_returns), width='stretch')

    # Rolling excess return
    st.subheader("Rolling Excess Return")
    st.plotly_chart(rolling_excess_return(portfolio_returns, benchmark_returns, dates, rolling_window),
                    width='stretch')

# Tab 5: Factors
with tab5:
    st.header("Factor Models")

    capm_results = run_capm(portfolio_returns, benchmark_returns, rf, periods_per_year)

    if factor_df is None:
        st.info("Upload Fama-French factor data to enable FF3 and FF5 models")
        model_choice = st.selectbox("Select Factor Model", ['CAPM'])
    else:
        model_choice = st.selectbox("Select Factor Model", ['CAPM', 'FF3', 'FF5'])

    if model_choice == 'CAPM':
        results = capm_results
    elif model_choice == 'FF3':
        ff3_results = run_ff3(portfolio_returns, factor_df, rf, periods_per_year)
        results = ff3_results
    else:
        ff5_results = run_ff5(portfolio_returns, factor_df, rf, periods_per_year)
        results = ff5_results

    st.subheader(f"{model_choice} Regression Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Alpha (annualized)", f"{results['alpha']:.2%}")
        st.metric("Alpha t-stat", f"{results['alpha_tstat']:.2f}")
        st.metric("Alpha p-value", f"{results['alpha_pvalue']:.4f}")

    with col2:
        st.metric("R-squared", f"{results['r_squared']:.3f}")
        st.metric("Adj R-squared", f"{results['adj_r_squared']:.3f}")
        st.metric("Durbin-Watson", f"{results['durbin_watson']:.2f}")

    st.subheader("Factor Loadings")
    st.plotly_chart(factor_loadings_bar(results), width='stretch')

    if factor_df is not None:
        st.subheader("Return Attribution")
        attribution = return_attribution(portfolio_returns, factor_df, rf, periods_per_year, results)
        st.json(attribution)

    st.subheader("Variance Decomposition")
    var_decomp = variance_decomposition(results)
    st.json(var_decomp)
    st.info(f"Systematic risk: {var_decomp['systematic']:.1%} (diversifiable if factor exposure can be diversified, "
            f"undiversifiable if concentrated in specific factors)")

# Tab 6: Forward Risk
with tab6:
    st.header("Forward-Looking Risk")

    # Monte Carlo simulation
    st.subheader("Monte Carlo Simulation (1-Year Projection)")

    sim_type = st.selectbox("Simulation type", ['Bootstrap', 'Parametric'])
    n_sims = st.number_input("Number of simulations", value=1000, min_value=100, max_value=10000)

    mc_results = run_monte_carlo(portfolio_returns, n_sims=n_sims, n_periods=periods_per_year)

    if sim_type == 'Bootstrap':
        percentiles = mc_results['bootstrap']['percentiles']
        prob_loss = mc_results['bootstrap']['probability_of_loss']
        exp_max_dd = mc_results['bootstrap']['expected_max_drawdown']
    else:
        percentiles = mc_results['parametric']['percentiles']
        prob_loss = mc_results['parametric']['probability_of_loss']
        exp_max_dd = mc_results['parametric']['expected_max_drawdown']

    st.plotly_chart(monte_carlo_fan_chart(percentiles, periods_per_year), width='stretch')

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Probability of Loss", f"{prob_loss:.1%}")
    with col2:
        st.metric("Expected Max Drawdown", f"{exp_max_dd:.2%}")
    with col3:
        st.metric("Median Final Value", f"{percentiles['p50'][-1]:.2f}")

    # Stress test
    st.subheader("Stress Test")

    alpha, beta = alpha_beta(portfolio_returns, benchmark_returns, rf, periods_per_year)

    benchmark_shocks = {
        'Market -10%': -0.10,
        'Market -20%': -0.20,
        'Market -30%': -0.30,
        '2008 Crisis': -0.37,
        'COVID Crash': -0.34
    }

    stress_results = stress_test(beta, benchmark_shocks)
    st.dataframe(stress_results, width='stretch')

    st.info("Stress test uses beta to estimate portfolio impact. "
            "Limitation: beta may increase during crises (correlations rise to 1), "
            "so actual losses could be worse.")

# Export section
st.sidebar.header("Export")

if st.sidebar.button("Download metrics as CSV"):
    metrics_df = pd.DataFrame({
        'Metric': portfolio_metrics.keys(),
        'Portfolio': portfolio_metrics.values(),
        'Benchmark': benchmark_metrics.values()
    })
    csv = metrics_df.to_csv(index=False)
    st.sidebar.download_button(
        "Download CSV",
        csv,
        "metrics.csv",
        "text/csv"
    )
