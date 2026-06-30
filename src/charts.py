"""Matplotlib charts: actual-vs-forecast per category + a seasonality view.

Writes PNGs into outputs/. A few of these previews are committed to the repo so
the report is viewable on GitHub without running anything.

Run standalone (requires data/sales.db to exist):
    python src/charts.py
"""

from __future__ import annotations

import os
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # headless / no display required
import matplotlib.pyplot as plt  # noqa: E402

from .forecast import CategoryForecast, run_forecast, _slug  # noqa: E402

OUTPUT_DIR = "outputs"


def plot_actual_vs_forecast(cf: CategoryForecast, out_dir: str = OUTPUT_DIR) -> str:
    """Plot history vs forecast (with confidence band) for one category."""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))

    hist = cf.history
    fc = cf.forecast

    ax.plot(hist["ds"], hist["y"], color="#1f3b73", lw=2, label="Actual")
    ax.plot(fc["ds"], fc["yhat"], color="#e07a1f", lw=2, ls="--", label="Forecast")
    ax.fill_between(
        fc["ds"], fc["yhat_lower"], fc["yhat_upper"],
        color="#e07a1f", alpha=0.15, label="Confidence interval",
    )

    title_mape = f"  |  backtest MAPE: {cf.mape:.1f}%" if cf.mape is not None else ""
    ax.set_title(f"{cf.category} — Monthly Revenue: Actual vs Forecast{title_mape}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()

    path = os.path.join(out_dir, f"actual_vs_forecast_{_slug(cf.category)}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_seasonality(results: Dict[str, CategoryForecast], out_dir: str = OUTPUT_DIR) -> str:
    """Plot the yearly seasonal component for each category on one axis."""
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))

    palette = ["#1f3b73", "#e07a1f", "#2a9d6f", "#9b2d6f"]
    for i, (cat, cf) in enumerate(sorted(results.items())):
        comp = cf.components.copy()
        # Average seasonal shape by calendar month for a clean 12-point curve.
        comp["month"] = comp["ds"].dt.month
        monthly = comp.groupby("month")["yearly"].mean().reindex(range(1, 13))
        ax.plot(monthly.index, monthly.values, marker="o", lw=2,
                color=palette[i % len(palette)], label=cat)

    ax.axhline(0, color="#888", lw=1, ls=":")
    ax.set_title("Yearly Seasonality by Category (revenue offset vs trend)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Month of year")
    ax.set_ylabel("Seasonal effect on revenue")
    ax.set_xticks(range(1, 13))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()

    path = os.path.join(out_dir, "seasonality.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def build_charts(results: Dict[str, CategoryForecast] = None,
                 out_dir: str = OUTPUT_DIR) -> Dict[str, str]:
    """Build all charts. If ``results`` is None, runs the forecast first."""
    if results is None:
        results = run_forecast()
    paths = {}
    for cat, cf in results.items():
        paths[f"actual_vs_forecast_{_slug(cat)}"] = plot_actual_vs_forecast(cf, out_dir)
    paths["seasonality"] = plot_seasonality(results, out_dir)
    return paths


if __name__ == "__main__":
    written = build_charts()
    for name, p in written.items():
        print(f"Wrote {p}")
