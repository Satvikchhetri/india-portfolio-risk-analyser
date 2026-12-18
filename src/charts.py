"""Matplotlib charts. Every function takes data in and returns a Figure,
so the CLI can save PNGs and Streamlit can render the same figure."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from .portfolio import drawdown_series

NAVY, TEAL, AMBER, GREY, RED = "#12355B", "#0E7C7B", "#D99A2B", "#6B7280", "#B42318"
PALETTE = [NAVY, TEAL, AMBER, "#7C4D9E", "#C05621", GREY]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#D1D5DB", "axes.grid": True,
    "grid.color": "#E5E7EB", "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 10, "legend.frameon": False,
})


def _finish(fig, ax, title, subtitle=None):
    ax.set_title(title, loc="left", pad=18 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=GREY)
    fig.tight_layout()
    return fig


def growth_chart(series: dict[str, pd.Series], subtitle=""):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for (label, s), colour in zip(series.items(), PALETTE):
        style = {"linewidth": 2.4} if "rebalanc" in label.lower() else {"linewidth": 1.8}
        if "Nifty" in label:
            style = {"linewidth": 1.8, "linestyle": "--", "color": GREY}
        else:
            style["color"] = colour
        ax.plot(s.index, s.values, label=f"{label}  (₹{s.iloc[-1]/100000:.2f} lakh)", **style)
    ax.set_yscale("log")
    ticks=[100000,150000,200000,300000,400000,500000,700000,1000000]
    lo=min(s.min() for s in series.values()); hi=max(s.max() for s in series.values())
    ax.set_yticks([x for x in ticks if lo*0.92 <= x <= hi*1.12])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"₹{v/100000:.1f}L"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Value (log scale)")
    ax.legend(loc="upper left", fontsize=9)
    return _finish(fig, ax, "Growth of a hypothetical ₹1 lakh", subtitle)


def drawdown_chart(series: dict[str, pd.Series], subtitle=""):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for (label, s), colour in zip(series.items(), PALETTE):
        dd = drawdown_series(s) * 100
        if "Nifty" in label:
            ax.plot(dd.index, dd, color=GREY, lw=1.4, ls="--", label=label)
        else:
            ax.fill_between(dd.index, dd, 0, color=colour, alpha=0.18)
            ax.plot(dd.index, dd, color=colour, lw=1.6, label=label)
        trough = dd.idxmin()
        ax.scatter([trough], [dd.min()], color=RED, zorder=5, s=28)
        ax.annotate(f"{dd.min():.1f}%  {trough.date()}", (trough, dd.min()),
                    textcoords="offset points", xytext=(6, -14), fontsize=9, color=RED)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylabel("Fall from previous peak")
    ax.legend(loc="lower left", fontsize=9)
    return _finish(fig, ax, "Drawdown: how far below the peak, and for how long", subtitle)


def correlation_heatmap(corr: pd.DataFrame, labels: dict, subtitle=""):
    names = [labels.get(c, c) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    ax.grid(False)
    image = ax.imshow(corr.values, cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="left")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if v > 0.62 else "#111827",
                    fontweight="bold" if i == j else "normal")
    fig.colorbar(image, ax=ax, shrink=0.85, label="Pearson correlation of daily returns")
    return _finish(fig, ax, "Correlation of daily returns", subtitle)


def rolling_beta_chart(betas: pd.DataFrame, labels: dict, subtitle=""):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    for col, colour in zip(betas.columns, PALETTE):
        ax.plot(betas.index, betas[col], lw=1.5, color=colour, label=labels.get(col, col))
    ax.axhline(1.0, color="#111827", lw=1.1, ls="--")
    ax.text(betas.index[0], 1.03, "beta = 1 (moves with the Nifty)", fontsize=9, color=GREY)
    ax.set_ylabel("252-day rolling beta vs Nifty 50")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9)
    return _finish(fig, ax, "Beta is not a constant", subtitle)


def rolling_volatility_chart(vol: pd.DataFrame, subtitle=""):
    fig, ax = plt.subplots(figsize=(10, 5.0))
    for col, colour in zip(vol.columns, PALETTE):
        ls = "--" if "Nifty" in col else "-"
        ax.plot(vol.index, vol[col] * 100, lw=1.6, ls=ls,
                color=GREY if "Nifty" in col else colour, label=col)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylabel("63-day annualised volatility")
    ax.legend(fontsize=9)
    return _finish(fig, ax, "Volatility arrives in bursts", subtitle)


def risk_return_scatter(summary: pd.DataFrame, labels: dict, risk_free: float, subtitle=""):
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, row in summary.iterrows():
        label = labels.get(name, name)
        is_portfolio = "portfolio" in str(name).lower() or "rebalanc" in str(name).lower()
        is_bench = "Nifty" in label
        ax.scatter(row["volatility"] * 100, row["cagr"] * 100,
                   s=190 if is_portfolio else 120,
                   marker="*" if is_portfolio else ("s" if is_bench else "o"),
                   color=NAVY if is_portfolio else (GREY if is_bench else TEAL),
                   edgecolors="white", linewidths=0.9, zorder=4)
        ax.annotate(f"{label}\nSharpe {row['sharpe']:.2f}",
                    (row["volatility"] * 100, row["cagr"] * 100),
                    textcoords="offset points",
                    xytext=(-8, 10) if label=="Larsen & Toubro" else (8,-18) if label=="Reliance" else (8,6),
                    ha="right" if label=="Larsen & Toubro" else "left", fontsize=9)
    ax.axhline(risk_free * 100, color=AMBER, ls=":", lw=1.4)
    ax.text(ax.get_xlim()[0], risk_free * 100 + 0.3,
            f"risk-free assumption {risk_free:.1%}", fontsize=9, color="#92600A")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("Annualised volatility  →  bumpier ride")
    ax.set_ylabel("CAGR  →")
    ax.margins(0.18)
    return _finish(fig, ax, "Return earned for the risk taken", subtitle)


def yearly_returns_chart(yearly: pd.DataFrame, subtitle=""):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    x = np.arange(len(yearly))
    width = 0.8 / len(yearly.columns)
    for i, col in enumerate(yearly.columns):
        ax.bar(x + (i - (len(yearly.columns) - 1) / 2) * width, yearly[col] * 100,
               width=width, label=col,
               color=GREY if "Nifty" in col else PALETTE[i])
    ax.axhline(0, color="#111827", lw=0.9)
    ax.set_xticks(x, [str(i) for i in yearly.index])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylabel("Calendar-year return")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9)
    return _finish(fig, ax, "Calendar-year returns: the average hides the journey", subtitle)
