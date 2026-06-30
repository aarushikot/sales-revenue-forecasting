"""Monthly revenue forecasting per category.

Reads monthly revenue per category from the SQLite fact table, fits a model per
category, forecasts the next 12 months, and captures trend/seasonality
components. A walk-forward backtest computes MAPE per category.

Primary engine: Facebook Prophet (`from prophet import Prophet`). Prophet 1.1.x
ships prebuilt Stan and runs fully offline. If Prophet is not importable in the
current environment, the module falls back to a transparent
trend + month-of-year seasonality regression so the pipeline (and the tests)
still run offline. The active engine is reported in the output and metrics.

Run standalone:
    python src/forecast.py
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

DB_PATH = os.path.join("data", "sales.db")
FORECAST_DIR = "forecasts"
DEFAULT_HORIZON = 12          # months to forecast
DEFAULT_BACKTEST_MONTHS = 6   # months held out for MAPE

# Detect Prophet once at import time.
try:  # pragma: no cover - exercised by environment, not unit tests
    from prophet import Prophet  # type: ignore

    _HAS_PROPHET = True
except Exception:  # pragma: no cover
    Prophet = None  # type: ignore
    _HAS_PROPHET = False


@dataclass
class CategoryForecast:
    category: str
    history: pd.DataFrame          # columns: ds, y
    forecast: pd.DataFrame         # columns: ds, yhat, yhat_lower, yhat_upper
    components: pd.DataFrame       # columns: ds, trend, yearly (seasonality)
    mape: Optional[float]          # backtest MAPE (percent), None if not enough data
    engine: str


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def read_monthly_revenue(db_path: str = DB_PATH) -> pd.DataFrame:
    """Return monthly revenue per category from the SQLite fact table.

    Columns: ds (month start, datetime), category, y (revenue).
    """
    conn = sqlite3.connect(db_path)
    try:
        query = (
            "SELECT substr(date, 1, 7) || '-01' AS month, "
            "category, SUM(revenue) AS revenue "
            "FROM fact_sales GROUP BY month, category ORDER BY month, category"
        )
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()
    df["ds"] = pd.to_datetime(df["month"])
    df = df.rename(columns={"revenue": "y"})
    return df[["ds", "category", "y"]]


# ---------------------------------------------------------------------------
# Forecast engines
# ---------------------------------------------------------------------------
def _fit_predict_prophet(history: pd.DataFrame, horizon: int):
    """Fit Prophet and return (forecast_df, components_df)."""
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="additive",
    )
    model.fit(history[["ds", "y"]])
    future = model.make_future_dataframe(periods=horizon, freq="MS")
    fcst = model.predict(future)
    forecast = fcst[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    yearly = fcst["yearly"] if "yearly" in fcst.columns else 0.0
    components = pd.DataFrame(
        {"ds": fcst["ds"], "trend": fcst["trend"], "yearly": yearly}
    )
    return forecast, components


def _fit_predict_fallback(history: pd.DataFrame, horizon: int):
    """Transparent fallback: linear trend + month-of-year seasonal offsets.

    Used only when Prophet is unavailable. Returns (forecast_df, components_df)
    with the same column contract as the Prophet path so downstream code and
    tests are engine-agnostic.
    """
    hist = history.sort_values("ds").reset_index(drop=True)
    n = len(hist)
    t = np.arange(n, dtype=float)
    y = hist["y"].to_numpy(dtype=float)

    # Linear trend via least squares.
    slope, intercept = np.polyfit(t, y, 1)
    trend_hist = intercept + slope * t

    # Month-of-year seasonal offsets (mean residual per calendar month).
    resid = y - trend_hist
    months = hist["ds"].dt.month.to_numpy()
    seasonal = {m: float(resid[months == m].mean()) for m in np.unique(months)}

    # Build future index.
    last = hist["ds"].iloc[-1]
    future_ds = pd.date_range(last, periods=horizon + 1, freq="MS")[1:]
    all_ds = pd.concat([hist["ds"], pd.Series(future_ds)], ignore_index=True)
    all_t = np.arange(len(all_ds), dtype=float)
    all_trend = intercept + slope * all_t
    all_months = all_ds.dt.month.to_numpy()
    all_season = np.array([seasonal.get(m, 0.0) for m in all_months])
    yhat = all_trend + all_season

    resid_std = float(resid.std(ddof=1)) if n > 1 else 0.0
    forecast = pd.DataFrame(
        {
            "ds": all_ds,
            "yhat": yhat,
            "yhat_lower": yhat - 1.96 * resid_std,
            "yhat_upper": yhat + 1.96 * resid_std,
        }
    )
    components = pd.DataFrame({"ds": all_ds, "trend": all_trend, "yearly": all_season})
    return forecast, components


# Tracks which engine actually produced forecasts in this process. Prophet can
# import successfully yet fail at construction/fit when its Stan backend
# (cmdstan) isn't available; in that case we transparently fall back and record
# the real engine used, so metrics never misreport what ran.
_ENGINE_USED = "prophet" if _HAS_PROPHET else "fallback_trend_seasonal"


def _fit_predict(history: pd.DataFrame, horizon: int):
    global _ENGINE_USED
    if _HAS_PROPHET:
        try:
            result = _fit_predict_prophet(history, horizon)
            _ENGINE_USED = "prophet"
            return result
        except Exception as exc:  # Prophet present but Stan backend unavailable, etc.
            import logging
            logging.getLogger(__name__).warning(
                "Prophet unavailable at runtime (%s: %s); using trend+seasonal fallback.",
                type(exc).__name__, exc,
            )
            _ENGINE_USED = "fallback_trend_seasonal"
    return _fit_predict_fallback(history, horizon)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def _mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = actual != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100.0)


def backtest_mape(history: pd.DataFrame, holdout: int = DEFAULT_BACKTEST_MONTHS) -> Optional[float]:
    """Hold out the last ``holdout`` months, forecast them, and return MAPE %.

    Returns None when there isn't enough history to form a meaningful split.
    """
    hist = history.sort_values("ds").reset_index(drop=True)
    if len(hist) <= holdout + 2:
        return None
    train = hist.iloc[:-holdout]
    test = hist.iloc[-holdout:]
    forecast, _ = _fit_predict(train, holdout)
    pred = forecast.set_index("ds").reindex(test["ds"])  # align on dates
    return _mape(test["y"].to_numpy(), pred["yhat"].to_numpy())


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def forecast_category(history: pd.DataFrame, category: str,
                      horizon: int = DEFAULT_HORIZON,
                      backtest_months: int = DEFAULT_BACKTEST_MONTHS) -> CategoryForecast:
    """Fit + forecast a single category's monthly revenue series."""
    history = history.sort_values("ds").reset_index(drop=True)
    forecast, components = _fit_predict(history, horizon)
    mape = backtest_mape(history, holdout=backtest_months)
    engine = _ENGINE_USED
    return CategoryForecast(
        category=category,
        history=history[["ds", "y"]].copy(),
        forecast=forecast,
        components=components,
        mape=mape,
        engine=engine,
    )


def run_forecast(db_path: str = DB_PATH, out_dir: str = FORECAST_DIR,
                 horizon: int = DEFAULT_HORIZON) -> Dict[str, CategoryForecast]:
    """Forecast every category and write per-category + combined CSVs."""
    os.makedirs(out_dir, exist_ok=True)
    monthly = read_monthly_revenue(db_path)
    results: Dict[str, CategoryForecast] = {}
    combined_rows: List[pd.DataFrame] = []

    for category, grp in monthly.groupby("category"):
        cf = forecast_category(grp, category, horizon=horizon)
        results[category] = cf

        out = cf.forecast.copy()
        out["category"] = category
        slug = _slug(category)
        out.to_csv(os.path.join(out_dir, f"forecast_{slug}.csv"), index=False)
        combined_rows.append(out)

    if combined_rows:
        combined = pd.concat(combined_rows, ignore_index=True)
        combined = combined[["category", "ds", "yhat", "yhat_lower", "yhat_upper"]]
        combined.to_csv(os.path.join(out_dir, "forecast_combined.csv"), index=False)

    return results


def _slug(category: str) -> str:
    return (
        category.lower()
        .replace("&", "and")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")
    )


if __name__ == "__main__":
    res = run_forecast()
    print(f"Forecast engine: {_ENGINE_USED}")
    for cat, cf in res.items():
        mape_str = f"{cf.mape:.2f}%" if cf.mape is not None else "n/a"
        print(f"  {cat}: backtest MAPE = {mape_str}")
