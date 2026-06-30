"""ETL: ingest raw synthetic sales -> clean -> validate -> load into SQLite.

Cleaning decisions (all logged via the returned ``CleaningReport``):
  * Parse ``date`` to real dates; drop rows with unparseable dates.
  * Standardize ``category`` casing/whitespace to a canonical set.
  * Coerce ``units`` and ``unit_price`` to numeric.
  * Drop rows missing the unrecoverable keys (date, category, units, price).
  * Recompute ``revenue = units * unit_price`` (raw revenue is untrusted).
  * Drop exact duplicate rows.

The cleaned fact table is loaded into ``data/sales.db`` (table ``fact_sales``).

Run standalone:
    python src/etl.py
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field, asdict
from typing import Dict, List

import pandas as pd

RAW_PATH = os.path.join("data", "raw_sales.csv")
DB_PATH = os.path.join("data", "sales.db")
SCHEMA_PATH = os.path.join("sql", "schema.sql")

CANONICAL_CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen"]

# Map normalized (lower, stripped, collapsed) category text -> canonical label.
_CATEGORY_LOOKUP = {c.lower(): c for c in CANONICAL_CATEGORIES}

KEY_COLUMNS = ["date", "category", "units", "unit_price"]


@dataclass
class CleaningReport:
    """Structured log of what the ETL did, useful for auditing/printing."""

    raw_rows: int = 0
    rows_after_dedupe: int = 0
    dropped_unparseable_date: int = 0
    dropped_missing_keys: int = 0
    standardized_categories: int = 0
    recomputed_revenue: int = 0
    final_rows: int = 0
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def _standardize_category(value) -> str:
    """Return the canonical category label, or NaN if unrecognized."""
    if pd.isna(value):
        return pd.NA
    normalized = " ".join(str(value).strip().lower().split())
    return _CATEGORY_LOOKUP.get(normalized, pd.NA)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a raw sales DataFrame. Returns (clean_df, report)."""
    report = CleaningReport(raw_rows=len(raw))
    df = raw.copy()

    # --- Drop exact duplicates first ---
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report.rows_after_dedupe = len(df)
    if before != len(df):
        report.notes.append(f"Removed {before - len(df)} exact duplicate row(s).")

    # --- Parse dates ---
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        report.dropped_unparseable_date = bad_dates
        df = df[df["date"].notna()].copy()
        report.notes.append(f"Dropped {bad_dates} row(s) with unparseable date.")

    # --- Standardize category casing/whitespace ---
    original_cat = df["category"].astype("string")
    df["category"] = df["category"].map(_standardize_category)
    changed = int((original_cat.str.strip() != df["category"]).fillna(True).sum())
    report.standardized_categories = changed
    if changed:
        report.notes.append(f"Standardized casing/whitespace on {changed} category value(s).")

    # --- Coerce numeric columns ---
    df["units"] = pd.to_numeric(df["units"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")

    # --- Drop rows missing unrecoverable keys ---
    before = len(df)
    df = df.dropna(subset=KEY_COLUMNS).copy()
    dropped = before - len(df)
    if dropped:
        report.dropped_missing_keys = dropped
        report.notes.append(f"Dropped {dropped} row(s) missing key field(s).")

    # --- Enforce sane dtypes / non-negative ---
    df = df[(df["units"] >= 0) & (df["unit_price"] > 0)].copy()
    df["units"] = df["units"].round().astype(int)
    df["unit_price"] = df["unit_price"].astype(float).round(2)

    # --- Recompute revenue from trusted components ---
    recomputed = (df["units"] * df["unit_price"]).round(2)
    report.recomputed_revenue = int((df.get("revenue").fillna(-1).round(2) != recomputed).sum()) \
        if "revenue" in df.columns else len(df)
    df["revenue"] = recomputed

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df = df[["date", "category", "units", "unit_price", "revenue"]].sort_values(
        ["date", "category"]
    ).reset_index(drop=True)

    report.final_rows = len(df)
    return df, report


def validate(df: pd.DataFrame) -> None:
    """Raise AssertionError if the cleaned frame violates expectations."""
    assert not df.empty, "Cleaned dataset is empty."
    for col in ["date", "category", "units", "unit_price", "revenue"]:
        assert col in df.columns, f"Missing required column: {col}"
        assert df[col].notna().all(), f"Null values present in column: {col}"
    bad = set(df["category"].unique()) - set(CANONICAL_CATEGORIES)
    assert not bad, f"Unexpected category labels after cleaning: {bad}"
    assert (df["units"] >= 0).all(), "Negative units found."
    assert (df["unit_price"] > 0).all(), "Non-positive unit_price found."
    # Revenue must equal units * price (recomputed).
    expected = (df["units"] * df["unit_price"]).round(2)
    assert (expected - df["revenue"]).abs().max() < 1e-6, "Revenue mismatch after recompute."


def load_to_sqlite(df: pd.DataFrame, db_path: str = DB_PATH,
                   schema_path: str = SCHEMA_PATH) -> None:
    """Create schema (if available) and load the fact table into SQLite."""
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        if os.path.exists(schema_path):
            with open(schema_path, "r", encoding="utf-8") as fh:
                conn.executescript(fh.read())
        df.to_sql("fact_sales", conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()


def run_etl(raw_path: str = RAW_PATH, db_path: str = DB_PATH) -> CleaningReport:
    """Full ETL: read raw CSV, clean, validate, load to SQLite."""
    raw = pd.read_csv(raw_path)
    clean_df, report = clean(raw)
    validate(clean_df)
    load_to_sqlite(clean_df, db_path=db_path)
    return report


if __name__ == "__main__":
    rpt = run_etl()
    print("ETL complete. Cleaning report:")
    for k, v in rpt.to_dict().items():
        print(f"  {k}: {v}")
