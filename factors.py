import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from typing import Dict, Tuple, Optional


def generate_synthetic_factors(dates: pd.Series, benchmark_returns: pd.Series) -> pd.DataFrame:
    np.random.seed(123)
    n = len(dates)

    mkt_rf = benchmark_returns

    smb = np.random.normal(0.0002, 0.003, n)

    hml = np.random.normal(0.0001, 0.003, n)

    rmw = np.random.normal(0.0001, 0.002, n)

    cma = np.random.normal(0.00005, 0.002, n)

    df = pd.DataFrame({
        'date': dates,
        'Mkt-RF': mkt_rf,
        'SMB': smb,
        'HML': hml,
        'RMW': rmw,
        'CMA': cma
    })

    return df


def load_factor_data(df: pd.DataFrame, dates: pd.Series) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    else:
        df = df.reset_index()
        df.columns = ['date'] + list(df.columns[1:])

    factor_df = pd.DataFrame({'date': dates})
    factor_df = factor_df.merge(df, on='date', how='inner')

    return factor_df


def run_capm(portfolio_returns: pd.Series, benchmark_returns: pd.Series,
             rf: float, periods_per_year: int) -> Dict:
    excess_portfolio = portfolio_returns - rf / periods_per_year
    excess_market = benchmark_returns - rf / periods_per_year

    X = sm.add_constant(excess_market)
    model = sm.OLS(excess_portfolio, X).fit(cov_type='HAC', cov_kwds={'maxlags': 1})

    return {
        'model': 'CAPM',
        'alpha': model.params['const'] * periods_per_year,
        'beta_market': model.params[excess_market.name],
        'alpha_tstat': model.tvalues['const'],
        'beta_tstat': model.tvalues[excess_market.name],
        'alpha_pvalue': model.pvalues['const'],
        'beta_pvalue': model.pvalues[excess_market.name],
        'alpha_se': model.bse['const'] * periods_per_year,
        'beta_se': model.bse[excess_market.name],
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'durbin_watson': durbin_watson(model.resid),
        'n_obs': model.nobs
    }


def run_ff3(portfolio_returns: pd.Series, factor_data: pd.DataFrame,
            rf: float, periods_per_year: int) -> Dict:
    excess_portfolio = portfolio_returns - rf / periods_per_year

    X = factor_data[['Mkt-RF', 'SMB', 'HML']]
    X = sm.add_constant(X)
    model = sm.OLS(excess_portfolio, X).fit(cov_type='HAC', cov_kwds={'maxlags': 1})

    return {
        'model': 'FF3',
        'alpha': model.params['const'] * periods_per_year,
        'beta_mkt': model.params['Mkt-RF'],
        'beta_smb': model.params['SMB'],
        'beta_hml': model.params['HML'],
        'alpha_tstat': model.tvalues['const'],
        'beta_mkt_tstat': model.tvalues['Mkt-RF'],
        'beta_smb_tstat': model.tvalues['SMB'],
        'beta_hml_tstat': model.tvalues['HML'],
        'alpha_pvalue': model.pvalues['const'],
        'beta_mkt_pvalue': model.pvalues['Mkt-RF'],
        'beta_smb_pvalue': model.pvalues['SMB'],
        'beta_hml_pvalue': model.pvalues['HML'],
        'alpha_se': model.bse['const'] * periods_per_year,
        'beta_mkt_se': model.bse['Mkt-RF'],
        'beta_smb_se': model.bse['SMB'],
        'beta_hml_se': model.bse['HML'],
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'durbin_watson': durbin_watson(model.resid),
        'n_obs': model.nobs
    }


def run_ff5(portfolio_returns: pd.Series, factor_data: pd.DataFrame,
            rf: float, periods_per_year: int) -> Dict:
    excess_portfolio = portfolio_returns - rf / periods_per_year

    X = factor_data[['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']]
    X = sm.add_constant(X)
    model = sm.OLS(excess_portfolio, X).fit(cov_type='HAC', cov_kwds={'maxlags': 1})

    return {
        'model': 'FF5',
        'alpha': model.params['const'] * periods_per_year,
        'beta_mkt': model.params['Mkt-RF'],
        'beta_smb': model.params['SMB'],
        'beta_hml': model.params['HML'],
        'beta_rmw': model.params['RMW'],
        'beta_cma': model.params['CMA'],
        'alpha_tstat': model.tvalues['const'],
        'beta_mkt_tstat': model.tvalues['Mkt-RF'],
        'beta_smb_tstat': model.tvalues['SMB'],
        'beta_hml_tstat': model.tvalues['HML'],
        'beta_rmw_tstat': model.tvalues['RMW'],
        'beta_cma_tstat': model.tvalues['CMA'],
        'alpha_pvalue': model.pvalues['const'],
        'beta_mkt_pvalue': model.pvalues['Mkt-RF'],
        'beta_smb_pvalue': model.pvalues['SMB'],
        'beta_hml_pvalue': model.pvalues['HML'],
        'beta_rmw_pvalue': model.pvalues['RMW'],
        'beta_cma_pvalue': model.pvalues['CMA'],
        'alpha_se': model.bse['const'] * periods_per_year,
        'beta_mkt_se': model.bse['Mkt-RF'],
        'beta_smb_se': model.bse['SMB'],
        'beta_hml_se': model.bse['HML'],
        'beta_rmw_se': model.bse['RMW'],
        'beta_cma_se': model.bse['CMA'],
        'r_squared': model.rsquared,
        'adj_r_squared': model.rsquared_adj,
        'durbin_watson': durbin_watson(model.resid),
        'n_obs': model.nobs
    }


def return_attribution(portfolio_returns: pd.Series, factor_data: pd.DataFrame,
                      rf: float, periods_per_year: int, model_results: Dict) -> Dict:
    excess_portfolio = portfolio_returns - rf / periods_per_year
    total_excess_return = excess_portfolio.mean() * periods_per_year

    if model_results['model'] == 'CAPM':
        market_excess = factor_data['Mkt-RF'].mean() * periods_per_year
        beta = model_results['beta_market']
        factor_contrib = beta * market_excess
        residual = total_excess_return - model_results['alpha'] - factor_contrib
        return {
            'alpha': model_results['alpha'],
            'market': factor_contrib,
            'residual': residual,
            'total': total_excess_return
        }

    elif model_results['model'] == 'FF3':
        contributions = {}
        factors = ['Mkt-RF', 'SMB', 'HML']
        betas = ['beta_mkt', 'beta_smb', 'beta_hml']
        for factor, beta_key in zip(factors, betas):
            factor_mean = factor_data[factor].mean() * periods_per_year
            contributions[factor] = model_results[beta_key] * factor_mean

        residual = total_excess_return - model_results['alpha'] - sum(contributions.values())
        contributions['alpha'] = model_results['alpha']
        contributions['residual'] = residual
        contributions['total'] = total_excess_return
        return contributions

    elif model_results['model'] == 'FF5':
        contributions = {}
        factors = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']
        betas = ['beta_mkt', 'beta_smb', 'beta_hml', 'beta_rmw', 'beta_cma']
        for factor, beta_key in zip(factors, betas):
            factor_mean = factor_data[factor].mean() * periods_per_year
            contributions[factor] = model_results[beta_key] * factor_mean

        residual = total_excess_return - model_results['alpha'] - sum(contributions.values())
        contributions['alpha'] = model_results['alpha']
        contributions['residual'] = residual
        contributions['total'] = total_excess_return
        return contributions


def variance_decomposition(model_results: Dict) -> Dict:
    r_squared = model_results['r_squared']
    systematic = r_squared
    idiosyncratic = 1 - r_squared

    return {
        'systematic': systematic,
        'idiosyncratic': idiosyncratic,
        'r_squared': r_squared
    }
