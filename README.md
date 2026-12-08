# Quant Tear Sheet

It's a dashboard for analyzing portfolio return and risk metrics. I built this to learn Python since I'm more experienced in C++. I also built it to understand how to measure investment performance.

## What It Does

This Streamlit dashboard lets you upload CSV files with portfolio and benchmark returns, then calculates and visualizes:

- **Performance Metrics**: CAGR, Sharpe ratio, Sortino ratio, Calmar ratio, max drawdown, VaR, CVaR, skewness, kurtosis
- **Rolling Metrics**: Rolling Sharpe, volatility, beta, and correlation over time
- **Benchmark Comparison**: Alpha, beta, tracking error, information ratio, up/down capture ratios
- **Factor Models**: CAPM, Fama-French 3-factor and 5-factor regressions
- **Risk Analysis**: Monte Carlo simulation and stress testing scenarios
- **Visualizations**: Equity curves, drawdown charts, return histograms, monthly heatmaps

## Why I Built This

I mostly code in C++ and wanted to learn Python for data analysis and finance. I built this project over 3 weeks to:

- Learn Python, pandas, and data visualization
- Understand how quantitative analysis actually works
- Build something practical that I could show to recruiters
- Learn about performance metrics used in the industry

It was challenging, I ran into several bugs with Streamlit's session state and data loading, but I worked through them myself (with occasional help from AI for explanations, not code).

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Data Format

Upload a CSV with these columns:
- `date`: Date
- `portfolio_return`: Returns in decimal (0.01 = 1%)
- `benchmark_return`: Benchmark returns in decimal

Optional factor data for Fama-French models:
- `date`, `Mkt-RF`, `SMB`, `HML`, `RMW`, `CMA`

## Testing

```bash
python test_metrics.py
python test_data_loader.py
python test_app_logic.py
```

## Contact

Email: souhailamharech2@gmail.com
