import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from typing import Dict


def equity_curve(df: pd.DataFrame, log_scale: bool = False) -> go.Figure:
    df_cum = df.copy()
    df_cum['portfolio_cum'] = (1 + df_cum['portfolio_return']).cumprod()
    df_cum['benchmark_cum'] = (1 + df_cum['benchmark_return']).cumprod()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_cum['date'],
        y=df_cum['portfolio_cum'],
        name='Portfolio',
        line=dict(color='blue')
    ))

    fig.add_trace(go.Scatter(
        x=df_cum['date'],
        y=df_cum['benchmark_cum'],
        name='Benchmark',
        line=dict(color='gray', dash='dash')
    ))

    fig.update_layout(
        title='Equity Curve: Growth of $1',
        xaxis_title='Date',
        yaxis_title='Cumulative Return',
        yaxis_type='log' if log_scale else 'linear',
        hovermode='x unified'
    )

    return fig


def return_histogram(returns: pd.Series, confidence: float = 0.95) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=returns,
        name='Actual Returns',
        nbinsx=50,
        histnorm='probability density',
        opacity=0.7
    ))

    x_range = np.linspace(returns.min(), returns.max(), 100)
    normal_pdf = stats.norm.pdf(x_range, returns.mean(), returns.std())

    fig.add_trace(go.Scatter(
        x=x_range,
        y=normal_pdf,
        name='Normal Distribution',
        line=dict(color='red', dash='dash')
    ))

    var = returns.quantile(1 - confidence)
    fig.add_vline(x=var, line_dash='dot', line_color='black',
                  annotation_text=f'VaR {int(confidence*100)}%: {var:.2%}')

    fig.update_layout(
        title='Return Distribution with Normal Overlay',
        xaxis_title='Return',
        yaxis_title='Density',
        barmode='overlay'
    )

    return fig


def monthly_returns_heatmap(returns: pd.Series, dates: pd.Series) -> go.Figure:
    df = pd.DataFrame({'date': dates, 'return': returns})
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month

    monthly = df.groupby(['year', 'month'])['return'].sum().reset_index()

    heatmap_data = monthly.pivot(index='year', columns='month', values='return')

    for month in range(1, 13):
        if month not in heatmap_data.columns:
            heatmap_data[month] = np.nan

    heatmap_data = heatmap_data[[m for m in range(1, 13)]]
    heatmap_data.columns = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                            'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    text_values = heatmap_data.map(lambda x: f'{x:.1%}' if pd.notna(x) else '')

    fig = go.Figure(data=go.Heatmap(
        z=heatmap_data.values,
        x=heatmap_data.columns,
        y=heatmap_data.index,
        colorscale='RdYlGn',
        zmid=0,
        text=text_values.values,
        texttemplate='%{text}',
        textfont={'size': 10}
    ))

    fig.update_layout(
        title='Monthly Returns Heatmap',
        xaxis_title='Month',
        yaxis_title='Year'
    )

    return fig


def underwater_chart(returns: pd.Series, dates: pd.Series) -> go.Figure:
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates,
        y=drawdown,
        name='Drawdown',
        fill='tozeroy',
        line=dict(color='red')
    ))

    fig.add_hline(y=0, line_color='black', line_width=1)

    fig.update_layout(
        title='Underwater Chart: Drawdowns from Peak',
        xaxis_title='Date',
        yaxis_title='Drawdown (%)',
        yaxis_tickformat='.1%'
    )

    return fig


def rolling_metrics_plot(rolling_data: dict, dates: pd.Series) -> go.Figure:
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Rolling Sharpe', 'Rolling Volatility',
                        'Rolling Beta', 'Rolling Correlation'),
        vertical_spacing=0.12
    )

    fig.add_trace(go.Scatter(
        x=dates, y=rolling_data['sharpe'],
        name='Sharpe', line=dict(color='blue')
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=dates, y=rolling_data['volatility'],
        name='Volatility', line=dict(color='green')
    ), row=1, col=2)

    fig.add_trace(go.Scatter(
        x=dates, y=rolling_data['beta'],
        name='Beta', line=dict(color='orange')
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=dates, y=rolling_data['correlation'],
        name='Correlation', line=dict(color='purple')
    ), row=2, col=2)

    fig.update_layout(
        title='Rolling Metrics',
        height=600,
        showlegend=False
    )

    fig.update_yaxes(title_text='Sharpe', row=1, col=1)
    fig.update_yaxes(title_text='Volatility', row=1, col=2)
    fig.update_yaxes(title_text='Beta', row=2, col=1)
    fig.update_yaxes(title_text='Correlation', row=2, col=2)

    return fig


def scatter_with_regression(returns: pd.Series, benchmark_returns: pd.Series) -> go.Figure:
    from scipy import stats
    slope, intercept, r_value, p_value, std_err = stats.linregress(benchmark_returns, returns)

    x_range = np.linspace(benchmark_returns.min(), benchmark_returns.max(), 100)
    y_line = intercept + slope * x_range

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=benchmark_returns,
        y=returns,
        mode='markers',
        name='Returns',
        marker=dict(opacity=0.5, size=4)
    ))

    fig.add_trace(go.Scatter(
        x=x_range,
        y=y_line,
        mode='lines',
        name=f'Regression (β={slope:.2f})',
        line=dict(color='red', width=2)
    ))

    fig.update_layout(
        title=f'Portfolio vs Benchmark Returns (R²={r_value**2:.3f})',
        xaxis_title='Benchmark Return',
        yaxis_title='Portfolio Return'
    )

    return fig


def rolling_excess_return(returns: pd.Series, benchmark_returns: pd.Series,
                          dates: pd.Series, window: int) -> go.Figure:
    active_returns = returns - benchmark_returns
    rolling_active = active_returns.rolling(window).mean()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates,
        y=rolling_active,
        name='Rolling Excess Return',
        line=dict(color='blue')
    ))

    fig.add_hline(y=0, line_color='black', line_width=1, line_dash='dash')

    fig.update_layout(
        title=f'Rolling {window}-Period Excess Return vs Benchmark',
        xaxis_title='Date',
        yaxis_title='Excess Return'
    )

    return fig


def factor_loadings_bar(model_results: Dict) -> go.Figure:
    model_name = model_results['model']

    if model_name == 'CAPM':
        factors = ['Market']
        betas = [model_results['beta_market']]
        pvalues = [model_results['beta_pvalue']]
    elif model_name == 'FF3':
        factors = ['Market', 'SMB', 'HML']
        betas = [model_results['beta_mkt'], model_results['beta_smb'], model_results['beta_hml']]
        pvalues = [model_results['beta_mkt_pvalue'], model_results['beta_smb_pvalue'],
                   model_results['beta_hml_pvalue']]
    elif model_name == 'FF5':
        factors = ['Market', 'SMB', 'HML', 'RMW', 'CMA']
        betas = [model_results['beta_mkt'], model_results['beta_smb'], model_results['beta_hml'],
                 model_results['beta_rmw'], model_results['beta_cma']]
        pvalues = [model_results['beta_mkt_pvalue'], model_results['beta_smb_pvalue'],
                   model_results['beta_hml_pvalue'], model_results['beta_rmw_pvalue'],
                   model_results['beta_cma_pvalue']]
    else:
        return go.Figure()

    labels = []
    for factor, pval in zip(factors, pvalues):
        if pval < 0.01:
            label = f'{factor}***'
        elif pval < 0.05:
            label = f'{factor}**'
        elif pval < 0.1:
            label = f'{factor}*'
        else:
            label = factor
        labels.append(label)

    colors = ['red' if pval < 0.05 else 'blue' for pval in pvalues]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=labels,
        y=betas,
        marker_color=colors
    ))

    fig.add_hline(y=0, line_color='black', line_width=1)

    fig.update_layout(
        title=f'{model_name} Factor Loadings (*** p<0.01, ** p<0.05, * p<0.1)',
        xaxis_title='Factor',
        yaxis_title='Loading (Beta)'
    )

    return fig


def monte_carlo_fan_chart(percentiles: Dict[str, np.ndarray], n_periods: int) -> go.Figure:
    periods = np.arange(1, n_periods + 1)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=periods,
        y=percentiles['p95'],
        name='95th percentile',
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=periods,
        y=percentiles['p5'],
        name='5th percentile',
        fill='tonexty',
        fillcolor='rgba(0,0,255,0.1)',
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=periods,
        y=percentiles['p75'],
        name='75th percentile',
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=periods,
        y=percentiles['p25'],
        name='25th percentile',
        fill='tonexty',
        fillcolor='rgba(0,0,255,0.2)',
        line=dict(color='rgba(0,0,0,0)'),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=periods,
        y=percentiles['p50'],
        name='Median',
        line=dict(color='blue', width=2)
    ))

    fig.update_layout(
        title='Monte Carlo Simulation: 1-Year Projection',
        xaxis_title='Period',
        yaxis_title='Cumulative Growth of $1',
        hovermode='x unified'
    )

    return fig
