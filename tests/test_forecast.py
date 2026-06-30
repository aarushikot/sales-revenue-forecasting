"""Tests for the forecasting logic (offline; engine-agnostic).

These run with either Prophet or the built-in fallback engine, so they pass in
any environment without network access.
"""

import numpy as np
import pandas as pd

from src.forecast import (
    forecast_category,
    backtest_mape,
    DEFAULT_HORIZON,
)


def _monthly_series(n_months=36, start="2021-01-01", seed=7):
    """Synthetic monthly revenue: trend + yearly seasonality + small noise."""
    rng = np.random.default_rng(seed)
    ds = pd.date_range(start, periods=n_months, freq="MS")
    t = np.arange(n_months)
    trend = 10000 + 120 * t
    seasonal = 1500 * np.sin(2 * np.pi * (ds.month - 1) / 12.0)
    noise = rng.normal(0, 300, n_months)
    y = trend + seasonal + noise
    return pd.DataFrame({"ds": ds, "y": y})


def test_forecast_returns_requested_horizon():
    hist = _monthly_series()
    cf = forecast_category(hist, "Electronics", horizon=DEFAULT_HORIZON)
    # Forecast frame spans history + horizon.
    assert len(cf.forecast) == len(hist) + DEFAULT_HORIZON
    # Future tail beyond the last history date == horizon.
    last_hist = hist["ds"].max()
    future = cf.forecast[cf.forecast["ds"] > last_hist]
    assert len(future) == DEFAULT_HORIZON


def test_forecast_expected_columns():
    hist = _monthly_series()
    cf = forecast_category(hist, "Apparel", horizon=6)
    for col in ["ds", "yhat", "yhat_lower", "yhat_upper"]:
        assert col in cf.forecast.columns
    for col in ["ds", "trend", "yearly"]:
        assert col in cf.components.columns


def test_forecast_custom_horizon():
    hist = _monthly_series()
    cf = forecast_category(hist, "Home & Kitchen", horizon=3)
    last_hist = hist["ds"].max()
    future = cf.forecast[cf.forecast["ds"] > last_hist]
    assert len(future) == 3


def test_forecast_values_finite_and_ordered_band():
    hist = _monthly_series()
    cf = forecast_category(hist, "Electronics", horizon=12)
    fc = cf.forecast
    assert np.isfinite(fc["yhat"]).all()
    # Confidence band is ordered: lower <= yhat <= upper.
    assert (fc["yhat_lower"] <= fc["yhat"] + 1e-6).all()
    assert (fc["yhat"] <= fc["yhat_upper"] + 1e-6).all()


def test_backtest_mape_reasonable():
    hist = _monthly_series()
    mape = backtest_mape(hist, holdout=6)
    assert mape is not None
    assert 0 <= mape < 100  # well-behaved synthetic series -> bounded error


def test_backtest_returns_none_for_short_series():
    short = _monthly_series(n_months=5)
    assert backtest_mape(short, holdout=6) is None
