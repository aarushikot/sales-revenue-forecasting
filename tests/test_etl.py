"""Tests for the ETL cleaning logic (fully offline)."""

import numpy as np
import pandas as pd
import pytest

from src.etl import clean, validate, CANONICAL_CATEGORIES


def _dirty_frame():
    """A compact dirty frame exercising every cleaning rule."""
    rows = [
        # clean baseline rows
        {"date": "2022-01-01", "category": "Electronics", "units": 10, "unit_price": 80.0, "revenue": 800.0},
        {"date": "2022-01-01", "category": "Apparel", "units": 5, "unit_price": 40.0, "revenue": 200.0},
        # inconsistent casing / whitespace
        {"date": "2022-01-02", "category": "  electronics ", "units": 12, "unit_price": 80.0, "revenue": 960.0},
        {"date": "2022-01-02", "category": "HOME & kitchen", "units": 7, "unit_price": 55.0, "revenue": 385.0},
        # wrong revenue -> must be recomputed
        {"date": "2022-01-03", "category": "Apparel", "units": 6, "unit_price": 40.0, "revenue": 1.0},
        # missing revenue -> recompute from units * price
        {"date": "2022-01-04", "category": "Electronics", "units": 9, "unit_price": 80.0, "revenue": np.nan},
        # missing units -> unrecoverable, drop
        {"date": "2022-01-05", "category": "Apparel", "units": np.nan, "unit_price": 40.0, "revenue": np.nan},
        # exact duplicate of the first row -> dedupe
        {"date": "2022-01-01", "category": "Electronics", "units": 10, "unit_price": 80.0, "revenue": 800.0},
        # unparseable date -> drop
        {"date": "not-a-date", "category": "Apparel", "units": 3, "unit_price": 40.0, "revenue": 120.0},
    ]
    return pd.DataFrame(rows)


def test_clean_produces_canonical_categories():
    df, _ = clean(_dirty_frame())
    assert set(df["category"].unique()).issubset(set(CANONICAL_CATEGORIES))
    # The messy casing variants resolved to canonical labels.
    assert "Electronics" in df["category"].values
    assert "Home & Kitchen" in df["category"].values


def test_clean_no_nulls_in_key_columns():
    df, _ = clean(_dirty_frame())
    for col in ["date", "category", "units", "unit_price", "revenue"]:
        assert df[col].notna().all(), f"nulls in {col}"


def test_clean_drops_and_dedupes():
    df, report = clean(_dirty_frame())
    # Started with 9 rows: 1 duplicate removed, 1 unparseable date dropped,
    # 1 missing-units row dropped -> 6 rows remain.
    assert report.rows_after_dedupe == 8  # after removing the 1 exact duplicate
    assert report.dropped_unparseable_date == 1
    assert report.dropped_missing_keys == 1
    assert report.final_rows == 6
    assert len(df) == 6


def test_clean_recomputes_revenue():
    df, _ = clean(_dirty_frame())
    expected = (df["units"] * df["unit_price"]).round(2)
    assert (expected - df["revenue"]).abs().max() < 1e-6
    # The intentionally-wrong revenue=1.0 row is fixed to 6 * 40 = 240.
    apparel = df[(df["date"] == "2022-01-03") & (df["category"] == "Apparel")]
    assert float(apparel["revenue"].iloc[0]) == pytest.approx(240.0)


def test_validate_accepts_clean_frame():
    df, _ = clean(_dirty_frame())
    validate(df)  # should not raise


def test_validate_rejects_unknown_category():
    df, _ = clean(_dirty_frame())
    bad = df.copy()
    bad.loc[bad.index[0], "category"] = "Toys"
    with pytest.raises(AssertionError):
        validate(bad)
