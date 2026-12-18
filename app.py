"""Streamlit dashboard:  streamlit run app.py

Deliberately thin. Every number and every chart comes from src/, so
the dashboard can never disagree with the CLI or the README.
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from src import charts
from src.data import BENCHMARK, DEFAULT_TICKERS, LABELS, clean_prices, fetch_prices
from src.portfolio import (
    backtest, correlation_matrix, daily_returns, rolling_beta,
    rolling_volatility, summarise,
)

st.set_page_config(page_title="India Portfolio Risk Analyser", layout="wide")
st.title("India Portfolio Risk Analyser")
st.caption(
    "Hypothetical portfolios of NSE stocks vs the Nifty 50. "
    "Past performance, adjusted closes, no tax. Not investment advice."
)


@st.cache_data(ttl=60 * 60 * 6, show_spinner="Downloading prices from Yahoo Finance…")
def load(tickers: tuple, start: str, end: str) -> pd.DataFrame:
    prices, _ = clean_prices(fetch_prices(list(tickers) + [BENCHMARK], start, end))
    return prices


with st.sidebar:
    st.header("Portfolio")
    chosen = st.multiselect(
        "Tickers", DEFAULT_TICKERS + ["TCS.NS", "SBIN.NS", "ITC.NS", "BHARTIARTL.NS",
                                      "AXISBANK.NS", "SUNPHARMA.NS", "TITAN.NS", "MARUTI.NS"],
        default=DEFAULT_TICKERS,
        format_func=lambda t: f"{LABELS.get(t, t)}  ({t})",
    )
    extra = st.text_input("Add a Yahoo ticker", placeholder="e.g. NESTLEIND.NS").strip().upper()
    if extra and extra not in chosen:
        chosen = chosen + [extra]
    equal = st.toggle("Equal weights", value=True)
    weights = {}
    for ticker in chosen:
        weights[ticker] = 1.0 if equal else st.slider(
            LABELS.get(ticker, ticker), 0, 100, 100 // max(len(chosen), 1))
    st.header("Assumptions")
    years = st.slider("Years of history", 2, 15, 10)
    risk_free = st.slider("Risk-free rate (%)", 0.0, 12.0, 6.5, 0.1) / 100
    cost_bps = st.slider("Cost per rebalance (bps of value traded)", 0, 100, 0, 5)
    initial = st.number_input("Hypothetical starting amount (₹)", 10_000, 10_000_000, 100_000, 10_000)

if len(chosen) < 2:
    st.warning("Pick at least two tickers — correlation and rebalancing need a portfolio.")
    st.stop()

end = dt.date.today()
start = end - dt.timedelta(days=int(365.25 * years))
try:
    prices = load(tuple(chosen), start.isoformat(), end.isoformat())
except Exception as exc:
    st.error(f"Price download failed ({exc}). Yahoo rate-limits; wait a minute and rerun.")
    st.stop()

stocks = prices[chosen]
strategies = {
    "Buy and hold": backtest(stocks, weights, initial, None, cost_bps),
    "Annual rebalancing": backtest(stocks, weights, initial, "YE", cost_bps),
    "Quarterly rebalancing": backtest(stocks, weights, initial, "QE", cost_bps),
}
benchmark = initial * prices[BENCHMARK] / prices[BENCHMARK].iloc[0]
summary = summarise(pd.concat([prices, pd.DataFrame(strategies)], axis=1),
                    risk_free, benchmark=BENCHMARK)
span = (f"{prices.index[0].date()} to {prices.index[-1].date()} · "
        f"{len(prices):,} trading days · risk-free {risk_free:.1%} · cost {cost_bps} bps")

cols = st.columns(4)
for col, name in zip(cols, ["Annual rebalancing", "Buy and hold", BENCHMARK, "Quarterly rebalancing"]):
    row = summary.loc[name]
    col.metric(LABELS.get(name, name), f"{row['cagr']:.1%} CAGR",
               f"vol {row['volatility']:.1%} · max DD {row['max_drawdown']:.1%}")

st.pyplot(charts.growth_chart({**strategies, "Nifty 50": benchmark}, span))
left, right = st.columns(2)
left.pyplot(charts.drawdown_chart(
    {"Annual rebalancing": strategies["Annual rebalancing"], "Nifty 50": benchmark}, span))
right.pyplot(charts.correlation_heatmap(correlation_matrix(daily_returns(prices)), LABELS, span))

rets = daily_returns(prices)
if len(rets) > 252:
    st.pyplot(charts.rolling_beta_chart(
        rolling_beta(rets[chosen], rets[BENCHMARK], 252).dropna(), LABELS, span))
values = pd.DataFrame({"Annual rebalancing": strategies["Annual rebalancing"], "Nifty 50": benchmark})
st.pyplot(charts.rolling_volatility_chart(rolling_volatility(daily_returns(values), 63).dropna(), span))

st.subheader("Metrics")
display = summary.copy()
display.index = [LABELS.get(i, i) for i in display.index]
st.dataframe(display.style.format({
    c: "{:.2%}" for c in ["total_return", "cagr", "volatility", "max_drawdown",
                          "best_day", "worst_day"]}
    | {"sharpe": "{:.2f}", "beta_vs_benchmark": "{:.2f}"}), width='stretch')
st.download_button("Download metrics (CSV)", summary.to_csv().encode(),
                   "summary_metrics.csv", "text/csv")
st.caption(
    "Limitations: tickers are chosen with hindsight, so this is not evidence the "
    "portfolio would have been picked in advance. ^NSEI is a price index (no "
    "dividends) while stock closes are dividend-adjusted, which flatters the "
    "stocks. Taxes, slippage and lot sizes are not modelled."
)
