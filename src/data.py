"""Download and cache adjusted-close prices from Yahoo Finance."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

LABELS = {
    "HDFCBANK.NS": "HDFC Bank",
    "RELIANCE.NS": "Reliance",
    "LT.NS": "Larsen & Toubro",
    "INFY.NS": "Infosys",
    "ADANIPORTS.NS": "Adani Ports",
    "^NSEI": "Nifty 50",
}
DEFAULT_TICKERS = ["HDFCBANK.NS", "RELIANCE.NS", "LT.NS", "INFY.NS", "ADANIPORTS.NS"]
BENCHMARK = "^NSEI"


def fetch_prices(tickers, start="2016-12-18", end="2026-12-18", retries=3) -> pd.DataFrame:
    """Adjusted closes, one column per ticker.

    `end` is exclusive in yfinance, so the default stops at the
    17 Dec 2026 close rather than including a partial intraday bar.
    Each ticker is fetched separately: a single multi-ticker call
    hides which symbol failed, and Yahoo rate-limits bursts.
    """
    import yfinance as yf

    series = {}
    for ticker in tickers:
        last_error = None
        for attempt in range(retries):
            try:
                frame = yf.download(
                    ticker, start=start, end=end, auto_adjust=True,
                    progress=False, threads=False,
                )
                if frame is None or frame.empty:
                    raise ValueError("empty response")
                close = frame["Close"]
                if isinstance(close, pd.DataFrame):  # MultiIndex columns
                    close = close.iloc[:, 0]
                series[ticker] = close.astype(float)
                break
            except Exception as exc:  # network, rate limit, bad symbol
                last_error = exc
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"Could not download {ticker}: {last_error}")
    prices = pd.DataFrame(series).sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices.index.name = "date"
    return prices


def clean_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep only days every series traded, and report what was dropped.

    Forward-filling would invent flat days and understate volatility
    and correlation, so incomplete rows are removed instead.
    """
    report = {
        "rows_downloaded": int(len(prices)),
        "missing_per_ticker": {c: int(prices[c].isna().sum()) for c in prices.columns},
        "duplicate_dates": int(prices.index.duplicated().sum()),
        "non_positive_prices": int((prices <= 0).sum().sum()),
    }
    clean = prices[~prices.index.duplicated(keep="last")].dropna()
    clean = clean[(clean > 0).all(axis=1)]
    report["rows_kept"] = int(len(clean))
    report["rows_dropped"] = report["rows_downloaded"] - report["rows_kept"]
    return clean, report


def load_or_fetch(cache: Path, tickers, start, end, refresh=False):
    if cache.exists() and not refresh:
        return pd.read_csv(cache, parse_dates=["date"], index_col="date")
    prices = fetch_prices(tickers, start=start, end=end)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices
