"""Power BI exports: build a small star-schema-ish set of CSVs.

Outputs into powerbi/:
  * fact_sales.csv  — one row per (date, category) with units/price/revenue
  * dim_date.csv    — date dimension (year, quarter, month, weekday, etc.)
  * forecast.csv    — combined forecast for all categories (history + future)

These are the inputs a user loads into Power BI Desktop to build the .pbix
report. We ship the data, not the binary .pbix (see powerbi/INSTRUCTIONS.md).

Run standalone (requires data/sales.db):
    python src/powerbi_export.py
"""

from __future__ import annotations

import os
import sqlite3

import pandas as pd

DB_PATH = os.path.join("data", "sales.db")
FORECAST_COMBINED = os.path.join("forecasts", "forecast_combined.csv")
PBI_DIR = "powerbi"


def export_fact_sales(db_path: str = DB_PATH, out_dir: str = PBI_DIR) -> str:
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM fact_sales ORDER BY date, category", conn)
    finally:
        conn.close()
    # Add a synthetic region so the BI report can demo drill-through by region.
    # Region is deterministically derived from the date (NOT real geography).
    df["region"] = _region_from_date(df["date"])
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "fact_sales.csv")
    df.to_csv(path, index=False)
    return path


def export_dim_date(db_path: str = DB_PATH, out_dir: str = PBI_DIR) -> str:
    conn = sqlite3.connect(db_path)
    try:
        dates = pd.read_sql_query("SELECT DISTINCT date FROM fact_sales ORDER BY date", conn)
    finally:
        conn.close()
    d = pd.to_datetime(dates["date"])
    dim = pd.DataFrame({"date": dates["date"]})
    dim["year"] = d.dt.year.values
    dim["quarter"] = d.dt.quarter.values
    dim["month"] = d.dt.month.values
    dim["month_name"] = d.dt.strftime("%B").values
    dim["month_start"] = d.dt.to_period("M").dt.start_time.dt.strftime("%Y-%m-%d").values
    dim["day"] = d.dt.day.values
    dim["weekday"] = d.dt.strftime("%A").values
    dim["is_weekend"] = (d.dt.weekday >= 5).values
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "dim_date.csv")
    dim.to_csv(path, index=False)
    return path


def export_forecast(forecast_combined: str = FORECAST_COMBINED, out_dir: str = PBI_DIR) -> str:
    fc = pd.read_csv(forecast_combined)
    fc = fc.rename(columns={"ds": "month"})
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "forecast.csv")
    fc.to_csv(path, index=False)
    return path


def _region_from_date(date_series: pd.Series) -> pd.Series:
    """Deterministically bucket rows into 4 synthetic regions (demo only)."""
    regions = ["North", "South", "East", "West"]
    day_of_year = pd.to_datetime(date_series).dt.dayofyear
    return day_of_year.mod(len(regions)).map(dict(enumerate(regions)))


def run_export(db_path: str = DB_PATH, out_dir: str = PBI_DIR) -> dict:
    paths = {
        "fact_sales": export_fact_sales(db_path, out_dir),
        "dim_date": export_dim_date(db_path, out_dir),
        "forecast": export_forecast(out_dir=out_dir),
    }
    return paths


if __name__ == "__main__":
    written = run_export()
    for name, p in written.items():
        print(f"Wrote {p}")
