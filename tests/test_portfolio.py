"""Tests against hand-calculated series -- no market data involved.

If these pass, a surprising result in the analysis is a property of
the data, not a bug in the arithmetic.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.portfolio import (  # noqa: E402
    annualised_volatility, backtest, beta, cagr, daily_returns,
    drawdown_series, max_drawdown, normalise_weights, rolling_beta,
    sharpe_ratio, summarise,
)


def series(values, start="2020-01-01", freq="D"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float)


def test_cagr_doubling_in_one_year():
    # 2021 is not a leap year: 365 days, so the 365.25 convention gives
    # a touch over 100%. Assert the exact formula, not a rounded guess.
    s = pd.Series([100.0, 200.0], index=pd.to_datetime(["2021-01-01", "2022-01-01"]))
    assert cagr(s) == pytest.approx(2 ** (365.25 / 365) - 1)


def test_cagr_ten_percent_compounded():
    idx = pd.to_datetime(["2016-01-01", "2026-01-01"])
    years = (idx[1] - idx[0]).days / 365.25
    s = pd.Series([100.0, 100 * 1.10 ** years], index=idx)
    assert cagr(s) == pytest.approx(0.10)


def test_cagr_ignores_the_path():
    calm = series([100, 110, 121], freq="365D")
    wild = series([100, 40, 121], freq="365D")
    assert cagr(calm) == pytest.approx(cagr(wild))


def test_daily_returns():
    r = daily_returns(series([100, 110, 99]))
    assert list(r.round(10)) == [0.10, -0.10]


def test_volatility_of_constant_returns_is_zero():
    assert annualised_volatility(series([0.001] * 50)) == pytest.approx(0.0)


def test_volatility_hand_calculated():
    r = series([0.01, -0.01, 0.01, -0.01])
    expected = np.std([0.01, -0.01, 0.01, -0.01], ddof=1) * np.sqrt(252)
    assert annualised_volatility(r) == pytest.approx(expected)


def test_sharpe_hand_calculated():
    r = series([0.002, -0.001, 0.003, 0.0])
    expected = (r.mean() * 252 - 0.065) / (r.std(ddof=1) * np.sqrt(252))
    assert sharpe_ratio(r, 0.065) == pytest.approx(expected)


def test_sharpe_is_zero_when_return_equals_risk_free():
    daily_rf = 0.065 / 252
    r = series([daily_rf + 0.01, daily_rf - 0.01] * 20)
    assert sharpe_ratio(r, 0.065) == pytest.approx(0.0, abs=1e-12)


def test_higher_risk_free_lowers_sharpe():
    r = series([0.002, -0.001, 0.003, 0.001] * 30)
    assert sharpe_ratio(r, 0.10) < sharpe_ratio(r, 0.0)


def test_max_drawdown_dates_and_depth():
    s = series([100, 120, 90, 60, 80, 130])  # peak 120 -> trough 60 = -50%
    dd = max_drawdown(s)
    assert dd["max_drawdown"] == pytest.approx(-0.5)
    assert dd["peak_date"] == s.index[1]
    assert dd["trough_date"] == s.index[3]
    assert dd["recovery_date"] == s.index[5]


def test_unrecovered_drawdown_has_no_recovery_date():
    dd = max_drawdown(series([100, 120, 60, 90]))
    assert dd["recovery_date"] is None
    assert dd["max_drawdown"] == pytest.approx(-0.5)


def test_rising_series_never_draws_down():
    assert (drawdown_series(series([1, 2, 3, 4])) == 0).all()


def test_beta_of_double_the_benchmark_is_two():
    bench = series([0.01, -0.02, 0.015, -0.005, 0.02] * 10)
    assert beta(2 * bench, bench) == pytest.approx(2.0)
    assert beta(bench, bench) == pytest.approx(1.0)
    assert beta(-bench, bench) == pytest.approx(-1.0)


def test_rolling_beta_recovers_a_known_beta():
    rng = np.random.default_rng(7)
    bench = series(rng.normal(0, 0.01, 400))
    out = rolling_beta(pd.DataFrame({"A": 1.5 * bench}), bench, window=252)
    assert out["A"].dropna().sub(1.5).abs().max() < 1e-9


def prices_frame():
    idx = pd.to_datetime(["2020-01-02", "2020-12-31", "2021-12-31", "2022-12-30"])
    return pd.DataFrame({"A": [100.0, 200.0, 200.0, 200.0],
                         "B": [100.0, 100.0, 200.0, 200.0]}, index=idx)


def test_buy_and_hold_hand_calculated():
    # ₹50k each: A doubles then sits still, B doubles a year later.
    v = backtest(prices_frame(), {"A": 0.5, "B": 0.5}, 100_000)
    assert list(v) == [100_000, 150_000, 200_000, 200_000]


def test_annual_rebalancing_sells_the_winner():
    # End-2020: ₹150k split 100/50 -> reset to 75/75. B then doubles,
    # so 75 + 150 = ₹225k, beating buy-and-hold because leadership rotated.
    v = backtest(prices_frame(), {"A": 0.5, "B": 0.5}, 100_000, "YE")
    assert v.iloc[-1] == pytest.approx(225_000)


def test_rebalancing_costs_money_when_one_asset_always_wins():
    idx = pd.to_datetime(["2020-01-02", "2020-12-31", "2021-12-31", "2022-12-30"])
    df = pd.DataFrame({"A": [100.0, 200.0, 400.0, 800.0], "B": [100.0] * 4}, index=idx)
    assert backtest(df, {"A": .5, "B": .5}, 100_000, "YE").iloc[-1] < \
        backtest(df, {"A": .5, "B": .5}, 100_000).iloc[-1]


def test_transaction_cost_is_charged_on_value_traded():
    free = backtest(prices_frame(), {"A": .5, "B": .5}, 100_000, "YE", cost_bps=0)
    costly = backtest(prices_frame(), {"A": .5, "B": .5}, 100_000, "YE", cost_bps=100)
    assert costly.iloc[-1] < free.iloc[-1]
    # First rebalance trades ₹25,000; 1% of that is ₹250 off ₹150,000.
    assert costly.iloc[1] == pytest.approx(149_750)


def test_single_asset_portfolio_tracks_that_asset():
    df = prices_frame()
    v = backtest(df, {"A": 1.0}, 100_000, "YE")
    assert list(v) == list(100_000 * df["A"] / df["A"].iloc[0])


def test_weights_are_normalised_and_validated():
    assert list(normalise_weights({"A": 2, "B": 2}, ["A", "B"])) == [0.5, 0.5]
    with pytest.raises(ValueError):
        normalise_weights({"A": -1, "B": 2}, ["A", "B"])
    with pytest.raises(ValueError):
        normalise_weights({}, ["A", "B"])


def test_backtest_drops_incomplete_days_rather_than_filling():
    df = prices_frame(); df.loc[df.index[1], "B"] = np.nan
    assert len(backtest(df, {"A": .5, "B": .5})) == 3


def test_summarise_shape_and_beta():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", periods=300)
    bench = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, 300))
    df = pd.DataFrame({"X": bench, "^NSEI": bench}, index=idx)
    out = summarise(df, benchmark="^NSEI")
    assert list(out.index) == ["X", "^NSEI"]
    assert out.loc["X", "beta_vs_benchmark"] == pytest.approx(1.0)
    assert out.loc["X", "max_drawdown"] <= 0
