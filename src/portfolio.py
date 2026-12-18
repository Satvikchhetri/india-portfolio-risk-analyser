"""Core maths for india-portfolio-risk-analyser.

Pure functions (no network, no plotting) so they can be unit-tested
against hand-calculated series and reused by both the CLI and the
Streamlit dashboard.

Conventions
-----------
* Prices are adjusted closes, indexed by trading day.
* Daily returns are simple returns: r_t = P_t / P_{t-1} - 1.
* Annualisation assumes 252 trading days per year.
* The default risk-free rate is 6.5% per year -- roughly what an
  Indian investor could earn on a short-term government / liquid-fund
  instrument over the period studied. It is a stated assumption, not
  a live rate, and every caller can override it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_RISK_FREE = 0.065


def daily_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return prices.pct_change().dropna(how="all")


def cagr(prices: pd.Series) -> float:
    """Compound annual growth rate from first to last observation.

    Uses elapsed calendar time (days / 365.25), not row count, so
    holidays and missing sessions do not distort the result.
    """
    prices = prices.dropna()
    if len(prices) < 2:
        return float("nan")
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1.0 / years) - 1.0)


def annualised_volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Sample std of daily returns scaled by sqrt(252)."""
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(trading_days))


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = DEFAULT_RISK_FREE,
    trading_days: int = TRADING_DAYS,
) -> float:
    """(annualised mean return - risk-free) / annualised volatility.

    Annualised mean is the arithmetic mean of daily returns x 252.
    That is the textbook Sharpe numerator; it is deliberately *not*
    CAGR, which would mix a geometric return with an arithmetic risk.
    """
    r = returns.dropna()
    vol = annualised_volatility(r, trading_days)
    if not vol or np.isnan(vol):
        return float("nan")
    return float((r.mean() * trading_days - risk_free) / vol)


def drawdown_series(prices: pd.Series) -> pd.Series:
    """Fraction below the running peak on each day (<= 0)."""
    p = prices.dropna()
    return p / p.cummax() - 1.0


def max_drawdown(prices: pd.Series) -> dict:
    """Worst peak-to-trough fall, with peak, trough and recovery dates.

    Recovery is the first later date the series closes at or above the
    old peak, or None if it had not recovered by the end of the data.
    """
    p = prices.dropna()
    dd = drawdown_series(p)
    trough = dd.idxmin()
    peak = p.loc[:trough].idxmax()
    after = p.loc[trough:]
    recovered = after[after >= p.loc[peak]]
    return {
        "max_drawdown": float(dd.loc[trough]),
        "peak_date": peak,
        "trough_date": trough,
        "recovery_date": recovered.index[0] if len(recovered) else None,
        "peak_value": float(p.loc[peak]),
        "trough_value": float(p.loc[trough]),
    }


def beta(returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Cov(asset, benchmark) / Var(benchmark) on aligned days."""
    df = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(df) < 3 or df.iloc[:, 1].var() == 0:
        return float("nan")
    return float(df.iloc[:, 0].cov(df.iloc[:, 1]) / df.iloc[:, 1].var())


def rolling_beta(
    returns: pd.DataFrame, benchmark: pd.Series, window: int = 252
) -> pd.DataFrame:
    """Rolling beta of each column vs the benchmark (default 1 year)."""
    bench_var = benchmark.rolling(window).var()
    return pd.DataFrame(
        {c: returns[c].rolling(window).cov(benchmark) / bench_var for c in returns.columns}
    )


def rolling_volatility(returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """Annualised rolling volatility (default ~3 months)."""
    return returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr(method="pearson")


def normalise_weights(weights: dict[str, float], tickers: list[str]) -> pd.Series:
    w = pd.Series({t: float(weights.get(t, 0.0)) for t in tickers}, dtype=float)
    if (w < 0).any():
        raise ValueError("Short positions are not supported: weights must be >= 0")
    if w.sum() <= 0:
        raise ValueError("Weights must sum to more than zero")
    return w / w.sum()


def backtest(
    prices: pd.DataFrame,
    weights: dict[str, float],
    initial: float = 100_000.0,
    rebalance: str | None = None,
    cost_bps: float = 0.0,
) -> pd.Series:
    """Portfolio value over time.

    rebalance: None (buy and hold), "YE"/"A" annual, "QE"/"Q" quarterly,
    "ME"/"M" monthly -- any pandas period alias. Rebalancing happens at
    the close of the last trading day of each period, back to target
    weights. `cost_bps` is charged on the value actually traded
    (half the sum of absolute position changes, because a rupee sold
    is a rupee bought) and deducted before the new positions are set.

    Taxes, slippage, bid-ask spread and lot sizes are not modelled.
    """
    prices = prices.dropna()
    if prices.empty:
        raise ValueError("No complete price rows to backtest")
    tickers = list(prices.columns)
    target = normalise_weights(weights, tickers)

    rebalance_dates: set = set()
    if rebalance:
        alias = {"A": "YE", "Y": "YE", "Q": "QE", "M": "ME"}.get(rebalance, rebalance)
        # Last actual trading day inside each calendar period.
        periods = prices.index.to_period({"YE": "Y", "QE": "Q", "ME": "M"}.get(alias, alias))
        last = pd.Series(prices.index, index=periods).groupby(level=0).last()
        rebalance_dates = set(last.iloc[:-1])  # no point trading on the final day

    shares = (initial * target) / prices.iloc[0]
    values = []
    for date, row in prices.iterrows():
        value = float((shares * row).sum())
        values.append(value)
        if date in rebalance_dates:
            desired = value * target
            traded = float((desired - shares * row).abs().sum() / 2.0)
            value_after_cost = value - traded * cost_bps / 10_000.0
            shares = (value_after_cost * target) / row
            values[-1] = value_after_cost
    return pd.Series(values, index=prices.index, name="portfolio_value")


def summarise(
    prices: pd.DataFrame, risk_free: float = DEFAULT_RISK_FREE,
    benchmark: str | None = None,
) -> pd.DataFrame:
    """One row of headline metrics per price series."""
    rets = daily_returns(prices)
    rows = {}
    for col in prices.columns:
        dd = max_drawdown(prices[col])
        rows[col] = {
            "start": prices[col].dropna().index[0].date(),
            "end": prices[col].dropna().index[-1].date(),
            "observations": int(prices[col].notna().sum()),
            "total_return": float(prices[col].dropna().iloc[-1] / prices[col].dropna().iloc[0] - 1),
            "cagr": cagr(prices[col]),
            "volatility": annualised_volatility(rets[col]),
            "sharpe": sharpe_ratio(rets[col], risk_free),
            "max_drawdown": dd["max_drawdown"],
            "drawdown_peak": dd["peak_date"].date(),
            "drawdown_trough": dd["trough_date"].date(),
            "drawdown_recovery": dd["recovery_date"].date() if dd["recovery_date"] is not None else None,
            "beta_vs_benchmark": beta(rets[col], rets[benchmark]) if benchmark and benchmark in rets else np.nan,
            "best_day": float(rets[col].max()),
            "worst_day": float(rets[col].min()),
        }
    return pd.DataFrame(rows).T
