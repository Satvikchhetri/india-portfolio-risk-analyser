# India Portfolio Risk Analyser

**How much risk does diversification actually remove — and does rebalancing pay for itself?**

A Python tool that pulls real NSE price history, measures return and risk properly (CAGR, volatility, Sharpe, drawdown, correlation, rolling beta), and backtests buy-and-hold against annual and quarterly rebalancing. It ships as a CLI that writes tables and charts, a Streamlit dashboard for exploring your own tickers and weights, and a tested maths module that both of them share.

The example portfolio is generic and illustrative: five large NSE names at 20% each — HDFC Bank, Reliance, Larsen & Toubro, Infosys and Adani Ports — measured against the Nifty 50. It isn't anybody's real holding, and the headline result comes with a warning that matters more than the number itself (see [Read this before the numbers](#read-this-before-the-numbers)).

> **Not investment advice.** This is a measurement exercise on past prices. Past performance doesn't predict future returns, and nothing here is a recommendation to buy or sell anything.

---

## What the data showed

**Period: 19 December 2016 to 17 December 2026 — 2,466 trading days.** Adjusted closes from Yahoo Finance via `yfinance`, risk-free rate assumed at 6.5% a year, hypothetical ₹1,00,000 starting amount, no tax.

| | Final value of ₹1 lakh | CAGR | Volatility | Sharpe | Max drawdown | Beta vs Nifty |
|---|---:|---:|---:|---:|---:|---:|
| Quarterly rebalancing | ₹5,42,883 | 18.4% | 19.1% | 0.66 | −41.3% | 1.06 |
| **Annual rebalancing** | **₹5,14,159** | **17.8%** | **19.2%** | **0.63** | **−41.3%** | **1.06** |
| Buy and hold | ₹4,82,617 | 17.1% | 19.3% | 0.59 | −41.2% | 1.07 |
| Nifty 50 (`^NSEI`, price index) | ₹3,16,623 | 12.2% | 16.2% | 0.41 | −38.4% | 1.00 |

### 1. Diversification removed about a third of the volatility, for free

This is the finding I'd trust, because it doesn't depend on having picked winners. The five stocks averaged **28.1%** annualised volatility on their own; the equal-weight portfolio ran at **19.2%** — **31.5% less** — while its CAGR of 17.8% sat *above* the 16.5% average of the five individual CAGRs. That happens because the stocks didn't move together: the average pairwise correlation of daily returns was just **0.33**.

![Risk and return](outputs/charts/05_risk_return.png)

The portfolio star sits well to the left of every stock that built it. Volatility partly cancels when you combine imperfectly correlated assets; returns don't.

### 2. Rebalancing helped here, by about 0.7 percentage points a year

Annual rebalancing turned ₹1 lakh into ₹5,14,159 against ₹4,82,617 for buy-and-hold — **₹31,543 more (+6.5% on the ending value), or 17.8% vs 17.1% CAGR** — with slightly lower volatility and a marginally deeper drawdown (−41.3% vs −41.2%, essentially the same). Quarterly did better again at 18.4%.

Why? Leadership rotated. Buy-and-hold let Adani Ports drift from 20% to **29.0%** of the portfolio while Infosys shrank to **12.1%** and HDFC Bank to 13.6%, so it kept adding exposure to whatever had already run. Rebalancing mechanically sold some of the winner each year and topped up the laggards, and over this particular decade the laggards tended to come back.

I wouldn't generalise that into "rebalancing adds 0.7% a year." Rebalancing is a bet against momentum: it wins when leadership rotates and loses when one asset compounds away from the rest for a decade. The unit tests include both cases on hand-built series, precisely so the tool doesn't have a thumb on the scale. What rebalancing reliably does is keep risk where you set it.

Costs didn't change the answer here. Charging 50 bps on every rupee traded — heavier than typical Indian delivery brokerage plus charges — cost the annual strategy only ₹1,356 over ten years (17.80% → 17.77% CAGR), because an annual reset trades so little. **Tax is the real omission**: each rebalance realises gains, and Indian capital-gains tax would eat considerably more than brokerage does. The quarterly edge in particular would shrink.

![Growth of ₹1 lakh](outputs/charts/01_growth_of_one_lakh.png)

### 3. The drawdown is the number that decides whether you'd have stayed

Both portfolios fell about **41%** peak to trough, from 13 January to 23 March 2020, against 38.4% for the Nifty. The rebalanced portfolio regained its old peak on 28 July 2020 — 197 days peak to recovery, faster than the Nifty's 300 — but that speed is only visible in hindsight. In March 2020 you wouldn't have known it.

Individual stocks were worse, and not always in 2020. L&T fell 54.4%, Adani Ports 52.9% (January 2018 to March 2020, so two years of falling before COVID finished the job). Infosys is the interesting one: its worst drawdown isn't COVID at all but **−48.2% from 13 December 2024 to 1 July 2026, still unrecovered** when the data ends. A decade-long CAGR of 11.3% hides a stock that has nearly halved in the last two years.

![Drawdown](outputs/charts/02_drawdown.png)

### 4. Infosys was the diversifier, and also the worst performer

| Stock | CAGR | Volatility | Sharpe | Max drawdown | Beta | Corr. with Nifty |
|---|---:|---:|---:|---:|---:|---:|
| Adani Ports | 21.5% | 36.2% | 0.55 | −52.9% | 1.24 | 0.56 |
| Larsen & Toubro | 18.8% | 26.1% | 0.55 | −54.4% | 1.10 | 0.68 |
| Reliance | 18.3% | 27.4% | 0.53 | −45.1% | 1.10 | 0.65 |
| HDFC Bank | 12.6% | 23.3% | 0.36 | −41.1% | 1.05 | 0.73 |
| Infosys | 11.3% | 27.3% | 0.30 | −48.2% | 0.83 | 0.49 |

The weakest pair in the whole matrix was **Infosys–Adani Ports at 0.19**; the strongest stock pair was **HDFC Bank–L&T at 0.47**, which makes sense, since both are geared to the domestic credit and capex cycle. Infosys had the lowest correlation with the Nifty (0.49) and the lowest beta (0.83) — an exporter earning dollars marches to a different drum — so it earned its place on risk grounds even while returning the least.

![Correlation](outputs/charts/03_correlation_heatmap.png)

### 5. Beta isn't a property of a stock; it's a description of a window

Full-period betas look tame: 0.83 to 1.24. Roll a 252-day window through the data and they wander enormously. Adani Ports' beta ranged from **0.71 to 2.17** (peaking in December 2023), Infosys from **0.30 to 1.42**, Reliance from 0.84 to 1.51, L&T from 0.76 to 1.47, HDFC Bank from 0.66 to 1.31. Anyone hedging with a beta copied off a screener is using a stale average of regimes that no longer exist.

![Rolling beta](outputs/charts/04_rolling_beta.png)

![Rolling volatility](outputs/charts/06_rolling_volatility.png)

![Calendar years](outputs/charts/07_calendar_year_returns.png)

Calendar years make the same point about averages: 2017 returned +45.8% and 2026 (year to date) −5.7% for the rebalanced portfolio, against +28.6% and −1.8% for the Nifty. No actual year looked much like 17.8%.

---

## Read this before the numbers

The portfolio beat the Nifty by 5.6 percentage points a year. **Don't read that as skill, and don't expect it to repeat.** Three biases are baked in, all pointing the same way:

1. **Hindsight selection.** These five are large, famous, still-standing names chosen today. A portfolio picked in 2016 could just as easily have held the era's other large names that later collapsed or were delisted. Survivorship bias alone can manufacture several points of apparent outperformance.
2. **The benchmark is handicapped.** `^NSEI` is a *price* index — it drops dividends — while the stock closes are dividend-adjusted. A fair comparison uses the Nifty 50 Total Return Index, which would have returned roughly 1–1.5 percentage points a year more. The tool uses `^NSEI` because Yahoo doesn't serve a clean long TRI series for it, and I'd rather state the handicap than hide it.
3. **No tax, no slippage, fractional shares.** Rebalancing sells at the closing price with no spread and no capital-gains tax.

So the honest claim isn't "five stocks beat the index." It's the risk arithmetic: how much volatility diversification removed, how deep and long the drawdowns were, how unstable beta is, and what rebalancing did under stated assumptions. Those conclusions survive the biases above; the outperformance doesn't.

---

## Method

**Data.** `yfinance` adjusted closes (`auto_adjust=True`), so splits, bonuses and dividends are folded into the price series. Each ticker is fetched separately with retries, because a single multi-ticker call hides which symbol failed. The default end date is exclusive, which stops the series at the last complete close instead of including a partial intraday bar.

**Cleaning.** 2,471 rows came back. The five stocks had no gaps; `^NSEI` was missing five sessions, so those days were dropped, leaving 2,466. I dropped rather than forward-filled on purpose — filling invents flat days, which understates volatility and correlation. There were no duplicate dates and no non-positive prices.

**Formulas** (all in [`src/portfolio.py`](src/portfolio.py), 252 trading days a year):

| Metric | Definition |
|---|---|
| Daily return | `P_t / P_{t-1} − 1` (simple, not log, so portfolio returns aggregate correctly) |
| CAGR | `(P_end / P_start)^(1/years) − 1`, with years from elapsed calendar days ÷ 365.25 rather than row count |
| Volatility | sample standard deviation of daily returns × √252 |
| Sharpe | `(mean daily return × 252 − risk-free) / volatility`, risk-free 6.5% |
| Max drawdown | minimum of `P_t / running peak − 1`, with peak, trough and recovery dates |
| Beta | `Cov(asset, Nifty) / Var(Nifty)` on aligned days; rolling version uses a 252-day window |
| Correlation | Pearson on daily returns — never on price levels, which trend and produce meaningless near-1 values |

Sharpe uses the arithmetic mean return, not CAGR. Mixing a geometric return with an arithmetic risk is a common error, and it systematically understates the ratio for volatile assets.

**Backtest.** The engine holds actual share counts, not weights, so drift emerges naturally rather than being approximated. Rebalancing happens at the close of the last trading day of each calendar year or quarter (found from the trading calendar itself, not assumed month-ends), back to target weights. Optional costs are charged in basis points on the value actually traded — half the sum of absolute position changes, since a rupee sold is a rupee bought — and deducted before the new positions are set. Nothing trades on the final day.

**Tests.** 22 unit tests check the maths against series I can calculate by hand: a doubling in a known number of days, a −50% drawdown with known dates, an unrecovered drawdown, beta of exactly 2, 1 and −1, a rebalancing case that must end at ₹2,25,000, a case where rebalancing must *lose*, and the exact rupee cost of a 100 bps charge. No market data is involved, so a surprising result in the analysis is a property of the data rather than a bug.

---

## Run it

```bash
git clone https://github.com/Satvikchhetri/india-portfolio-risk-analyser.git
cd india-portfolio-risk-analyser
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest tests -q          # 22 tests, no network needed
python analysis.py       # uses the committed price cache
python analysis.py --refresh                                  # re-download
python analysis.py --start 2019-01-01 --risk-free 0.07 --cost-bps 25
python analysis.py --tickers TCS.NS SBIN.NS ITC.NS TITAN.NS   # different portfolio

streamlit run app.py     # dashboard: pick tickers, weights, period, assumptions
```

`analysis.py` writes seven charts to `outputs/charts/` and, to `outputs/tables/`, the adjusted closes, summary metrics, correlation matrix, rolling betas, daily portfolio values, calendar-year returns, final buy-and-hold weights, a rebalancing-cost sensitivity table, and `findings.json` — every number quoted in this README, machine-readable.

The dashboard is deliberately thin: it imports the same `src/` functions as the CLI, so the two can't drift apart and disagree.

```
india-portfolio-risk-analyser/
├── analysis.py            # CLI: fetch → clean → metrics → backtest → charts
├── app.py                 # Streamlit dashboard over the same functions
├── src/
│   ├── portfolio.py       # pure maths: CAGR, Sharpe, drawdown, beta, backtest
│   ├── data.py            # yfinance download, cache, cleaning report
│   └── charts.py          # matplotlib figures (saved by CLI, rendered by app)
├── tests/test_portfolio.py
└── outputs/
    ├── charts/            # 7 PNGs
    └── tables/            # CSVs + findings.json
```

## Limitations and what I'd do next

- **Benchmark:** swap `^NSEI` for the Nifty 50 TRI from NSE's own files. This is the single biggest correction available.
- **Tax:** model Indian capital-gains tax on each rebalance, with the holding period tracked per lot. I expect it to matter far more than brokerage.
- **Selection bias:** run the same engine on the Nifty's actual 2016 constituents, including the ones that later left the index, to see how much of the "outperformance" was survivorship.
- **Corporate actions:** adjusted closes are only as good as Yahoo's adjustment factors. Demergers — Reliance spinning off Jio Financial in 2023, for instance — aren't always handled the way a shareholder experienced them, since the spun-off shares aren't tracked as a continuing holding.
- **Risk measures:** volatility treats a pleasant surprise and a crash identically. Sortino, downside deviation, value-at-risk and drawdown duration would describe the experience better.
- **Robustness:** one start date is one sample. Rolling start dates, or a bootstrap over return blocks, would show how much of the rebalancing edge is luck of the calendar.
- **Real-world frictions:** fractional shares, closing-price fills, no spread, no circuit limits, and equal weights that a real ₹1 lakh couldn't hit exactly given share prices.

## Data source

Yahoo Finance historical prices via [`yfinance`](https://github.com/ranaroussi/yfinance), downloaded 18 December 2026 and cached in `outputs/tables/adjusted_close.csv` so the published numbers stay reproducible even after Yahoo revises its adjustments. Re-running with `--refresh` may move figures slightly as new dividends change the adjustment factors.

---

*Built by Satvik Kumar Chhetri. Hypothetical portfolios throughout; not investment advice.*
