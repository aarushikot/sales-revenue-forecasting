"""Synthetic retail sales data generator.

Produces ~3 years of DAILY sales across exactly 3 product categories with an
upward trend, yearly seasonality, weekly pattern, and noise. A handful of
intentionally "dirty" rows are injected (missing values, inconsistent casing,
duplicates) so the ETL layer has something real to clean.

The output is 100% SYNTHETIC and seeded for reproducibility.

Run standalone:
    python src/generate_data.py
"""

from __future__ import annotations

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
START_DATE = date(2022, 1, 1)
N_DAYS = 365 * 3 + 1  # ~3 years of daily data (inclusive)

# Exactly three product categories. The "messy" casing variants below are
# injected on purpose for the ETL to standardize.
CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen"]

# Per-category base demand, trend slope (units/day), seasonal amplitude, and
# a representative unit price. Tuned so the three categories look distinct.
CATEGORY_PARAMS = {
    "Electronics": dict(base=120.0, trend=0.05, season_amp=35.0, price=85.0),
    "Apparel": dict(base=90.0, trend=0.03, season_amp=45.0, price=40.0),
    "Home & Kitchen": dict(base=70.0, trend=0.04, season_amp=20.0, price=55.0),
}

DEFAULT_OUTPUT = os.path.join("data", "raw_sales.csv")


def _seasonal_factor(day_index: int, amp: float) -> float:
    """Yearly seasonal swing (peaks late in the year for holiday season)."""
    # Shift so the peak lands around late November (day ~330).
    phase = 2.0 * np.pi * (day_index % 365) / 365.0
    yearly = amp * np.sin(phase - np.pi / 2.0)
    return yearly


def _weekly_factor(d: date) -> float:
    """Weekend uplift in retail demand."""
    return 18.0 if d.weekday() >= 5 else 0.0


def generate(output_path: str = DEFAULT_OUTPUT, seed: int = SEED) -> pd.DataFrame:
    """Generate the synthetic raw sales dataset and write it to ``output_path``.

    Returns the DataFrame that was written (including the dirty rows).
    """
    rng = np.random.default_rng(seed)
    rows = []

    for cat in CATEGORIES:
        params = CATEGORY_PARAMS[cat]
        for i in range(N_DAYS):
            d = START_DATE + timedelta(days=i)
            mean_units = (
                params["base"]
                + params["trend"] * i
                + _seasonal_factor(i, params["season_amp"])
                + _weekly_factor(d)
            )
            mean_units = max(mean_units, 5.0)
            units = int(rng.normal(mean_units, mean_units * 0.10))
            units = max(units, 0)

            # Unit price wobbles a little around the category baseline.
            unit_price = round(params["price"] * rng.normal(1.0, 0.03), 2)
            unit_price = max(unit_price, 1.0)

            revenue = round(units * unit_price, 2)
            rows.append(
                {
                    "date": d.isoformat(),
                    "category": cat,
                    "units": units,
                    "unit_price": unit_price,
                    "revenue": revenue,
                }
            )

    df = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Inject intentional "dirty" rows for the ETL to clean. These are
    # deliberately messy and are documented in the README.
    # ------------------------------------------------------------------
    dirty = _build_dirty_rows(df, rng)
    df = pd.concat([df, dirty], ignore_index=True)

    # Shuffle so dirty rows aren't all clustered at the end.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _build_dirty_rows(clean_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Construct a small set of intentionally malformed rows."""
    dirty_rows = []

    # 1. Inconsistent category casing / whitespace.
    dirty_rows.append(
        {
            "date": "2022-06-15",
            "category": "  electronics ",
            "units": 130,
            "unit_price": 84.0,
            "revenue": 130 * 84.0,
        }
    )
    dirty_rows.append(
        {
            "date": "2022-07-20",
            "category": "APPAREL",
            "units": 88,
            "unit_price": 41.0,
            "revenue": 88 * 41.0,
        }
    )
    dirty_rows.append(
        {
            "date": "2023-03-10",
            "category": "home & KITCHEN",
            "units": 75,
            "unit_price": 54.0,
            "revenue": 75 * 54.0,
        }
    )

    # 2. Missing revenue (should be recomputed from units * unit_price).
    dirty_rows.append(
        {
            "date": "2023-05-01",
            "category": "Electronics",
            "units": 100,
            "unit_price": 90.0,
            "revenue": np.nan,
        }
    )

    # 3. Missing units (unrecoverable -> row should be dropped).
    dirty_rows.append(
        {
            "date": "2023-08-12",
            "category": "Apparel",
            "units": np.nan,
            "unit_price": 39.0,
            "revenue": np.nan,
        }
    )

    # 4. Stale / wrong revenue that must be recomputed.
    dirty_rows.append(
        {
            "date": "2023-09-09",
            "category": "Home & Kitchen",
            "units": 60,
            "unit_price": 55.0,
            "revenue": 1.0,  # clearly wrong, ETL recomputes to 3300.0
        }
    )

    # 5. Exact duplicates of two existing clean rows (to be de-duplicated).
    n = len(clean_df)
    dup_idx = [min(5, n - 1), min(n // 2, n - 1)]
    sample_dupes = clean_df.iloc[dup_idx].copy()
    dirty_rows.extend(sample_dupes.to_dict("records"))

    return pd.DataFrame(dirty_rows)


if __name__ == "__main__":
    out = generate()
    print(f"Wrote {len(out):,} rows to {DEFAULT_OUTPUT}")
