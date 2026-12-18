#!/usr/bin/env python3
"""Run the full analysis and write tables, charts and a findings JSON.

    python analysis.py                 # use the cache if present
    python analysis.py --refresh       # re-download from Yahoo Finance
    python analysis.py --start 2019-01-01 --risk-free 0.07 --cost-bps 20

The example portfolio is generic and illustrative: five large NSE
names at 20% each. It is not anybody's real holding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import charts
from src.data import BENCHMARK, DEFAULT_TICKERS, LABELS, clean_prices, load_or_fetch
from src.portfolio import (
    DEFAULT_RISK_FREE, backtest, correlation_matrix, daily_returns,
    rolling_beta, rolling_volatility, summarise,
)

ROOT = Path(__file__).resolve().parent
INITIAL = 100_000.0  # hypothetical ₹1 lakh


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--benchmark", default=BENCHMARK)
    p.add_argument("--start", default="2016-12-18")
    p.add_argument("--end", default="2026-12-18", help="exclusive, as in yfinance")
    p.add_argument("--risk-free", type=float, default=DEFAULT_RISK_FREE)
    p.add_argument("--cost-bps", type=float, default=0.0,
                   help="cost charged on value traded at each rebalance")
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()

    tables, chart_dir = ROOT / "outputs/tables", ROOT / "outputs/charts"
    tables.mkdir(parents=True, exist_ok=True); chart_dir.mkdir(parents=True, exist_ok=True)
    raw = load_or_fetch(tables / "adjusted_close.csv", args.tickers + [args.benchmark],
                        args.start, args.end, refresh=args.refresh)
    prices, quality = clean_prices(raw)
    stocks = prices[args.tickers]
    weights = {t: 1.0 / len(args.tickers) for t in args.tickers}

    strategies = {
        "Buy and hold": backtest(stocks, weights, INITIAL, None, args.cost_bps),
        "Annual rebalancing": backtest(stocks, weights, INITIAL, "YE", args.cost_bps),
        "Quarterly rebalancing": backtest(stocks, weights, INITIAL, "QE", args.cost_bps),
    }
    bench_value = INITIAL * prices[args.benchmark] / prices[args.benchmark].iloc[0]
    bench_value.name = LABELS.get(args.benchmark, args.benchmark)

    # --- tables -----------------------------------------------------------
    combined = pd.concat([prices, pd.DataFrame(strategies)], axis=1)
    summary = summarise(combined, args.risk_free, benchmark=args.benchmark)
    summary.insert(0, "label", [LABELS.get(i, i) for i in summary.index])
    summary.to_csv(tables / "summary_metrics.csv")

    rets = daily_returns(prices)
    corr = correlation_matrix(rets)
    corr.to_csv(tables / "correlation_matrix.csv")
    betas = rolling_beta(rets[args.tickers], rets[args.benchmark], 252)
    betas.to_csv(tables / "rolling_beta_252d.csv")
    pd.DataFrame({**strategies, bench_value.name: bench_value}).to_csv(tables / "portfolio_values.csv")

    values = pd.DataFrame({"Annual rebalancing": strategies["Annual rebalancing"],
                           "Buy and hold": strategies["Buy and hold"],
                           bench_value.name: bench_value})
    year_ends = values.groupby(values.index.year).last()  # pandas-version proof
    yearly = year_ends.pct_change()
    # First calendar year is partial unless data starts on 1 Jan, so it is
    # measured from the first observation and flagged in the README.
    yearly.iloc[0] = year_ends.iloc[0] / values.iloc[0] - 1
    yearly.to_csv(tables / "calendar_year_returns.csv")

    # Rebalancing with a realistic cost, as a sensitivity check
    cost_rows = {}
    for bps in (0, 10, 25, 50):
        for name, alias in (("annual", "YE"), ("quarterly", "QE")):
            s = backtest(stocks, weights, INITIAL, alias, bps)
            cost_rows[f"{name}_{bps}bps"] = {
                "strategy": name, "cost_bps": bps,
                "final_value": float(s.iloc[-1]),
                "cagr": float(summarise(s.to_frame("x"), args.risk_free).iloc[0]["cagr"]),
            }
    pd.DataFrame(cost_rows).T.to_csv(tables / "rebalancing_cost_sensitivity.csv", index=False)

    # Drift: what buy-and-hold weights became
    final_positions = (INITIAL / len(args.tickers) / stocks.iloc[0]) * stocks.iloc[-1]
    drift = (final_positions / final_positions.sum()).rename("buy_and_hold_final_weight")
    drift.to_csv(tables / "buy_and_hold_final_weights.csv")

    # Correlation extremes among the stocks only (benchmark excluded)
    stock_corr = corr.loc[args.tickers, args.tickers]
    pairs = [(stock_corr.iloc[i, j], args.tickers[i], args.tickers[j])
             for i in range(len(args.tickers)) for j in range(i + 1, len(args.tickers))]
    pairs.sort()

    findings = {
        "data": {"tickers": args.tickers, "benchmark": args.benchmark,
                 "start": str(prices.index[0].date()), "end": str(prices.index[-1].date()),
                 "trading_days": int(len(prices)), "quality": quality,
                 "risk_free": args.risk_free, "cost_bps_headline": args.cost_bps,
                 "weights": weights, "initial": INITIAL},
        "summary": json.loads(summary.to_json(orient="index", date_format="iso")),
        "final_values": {k: float(v.iloc[-1]) for k, v in strategies.items()}
                        | {bench_value.name: float(bench_value.iloc[-1])},
        "correlation_lowest": {"value": float(pairs[0][0]), "pair": pairs[0][1:]},
        "correlation_highest": {"value": float(pairs[-1][0]), "pair": pairs[-1][1:]},
        "mean_pairwise_correlation": float(np.mean([p[0] for p in pairs])),
        "correlation_with_benchmark": {t: float(corr.loc[t, args.benchmark]) for t in args.tickers},
        "rolling_beta_range": {c: {"min": float(betas[c].min()), "max": float(betas[c].max()),
                                   "latest": float(betas[c].dropna().iloc[-1]),
                                   "min_date": str(betas[c].idxmin().date()),
                                   "max_date": str(betas[c].idxmax().date())} for c in betas},
        "buy_and_hold_final_weights": {k: float(v) for k, v in drift.items()},
        "cost_sensitivity": cost_rows,
        "calendar_year_returns": {str(k): {c: float(v) for c, v in row.items()}
                                  for k, row in yearly.iterrows()},
    }
    (tables / "findings.json").write_text(json.dumps(findings, indent=2))

    # --- charts -----------------------------------------------------------
    span = f"{prices.index[0].date()} to {prices.index[-1].date()} · {len(prices):,} trading days · adjusted closes · hypothetical, no tax"
    figures = {
        "01_growth_of_one_lakh.png": charts.growth_chart(
            {**strategies, bench_value.name: bench_value}, span),
        "02_drawdown.png": charts.drawdown_chart(
            {"Annual rebalancing": strategies["Annual rebalancing"],
             bench_value.name: bench_value}, span),
        "03_correlation_heatmap.png": charts.correlation_heatmap(corr, LABELS, span),
        "04_rolling_beta.png": charts.rolling_beta_chart(betas.dropna(), LABELS, span),
        "05_risk_return.png": charts.risk_return_scatter(
            summary.loc[args.tickers + [args.benchmark, "Annual rebalancing"]].astype(
                {"volatility": float, "cagr": float, "sharpe": float}),
            LABELS, args.risk_free, span),
        "06_rolling_volatility.png": charts.rolling_volatility_chart(
            rolling_volatility(daily_returns(values), 63).dropna(), span),
        "07_calendar_year_returns.png": charts.yearly_returns_chart(yearly.iloc[1:], span + " · 2026 is year-to-date, partial 2016 omitted"),
    }
    for name, fig in figures.items():
        fig.savefig(chart_dir / name, dpi=180, bbox_inches="tight")

    pd.set_option("display.width", 160)
    print(f"{prices.index[0].date()} -> {prices.index[-1].date()}  {len(prices):,} trading days")
    print("quality:", quality)
    print(summary[["label", "cagr", "volatility", "sharpe", "max_drawdown",
                   "beta_vs_benchmark"]].round(4).to_string())
    print("\nfinal values:", {k: round(v) for k, v in findings["final_values"].items()})
    print("corr low/high:", findings["correlation_lowest"], findings["correlation_highest"])
    print(f"\nWrote {len(figures)} charts to {chart_dir} and tables to {tables}")
    return findings


if __name__ == "__main__":
    main()
