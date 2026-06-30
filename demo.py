"""End-to-end demo for the Sales & Revenue Trend Analysis pipeline.

Runs the full pipeline on SYNTHETIC data and writes artifacts:

    generate_data -> etl (SQLite) -> forecast (Prophet) -> charts -> Power BI export

Artifacts:
    data/raw_sales.csv          raw synthetic data (with dirty rows)
    data/sales.db               cleaned SQLite fact table
    forecasts/forecast_*.csv    per-category + combined forecasts
    outputs/*.png               actual-vs-forecast + seasonality charts
    powerbi/*.csv               BI-ready star-schema exports
    outputs/metrics.json        summary metrics (MAPE, totals, horizon)

Usage (from repo root):
    python demo.py
"""

from __future__ import annotations

import json
import os
import sqlite3

from src.generate_data import generate
from src.etl import run_etl
from src.forecast import run_forecast, DEFAULT_HORIZON
from src.charts import build_charts
from src.powerbi_export import run_export

OUTPUTS_DIR = "outputs"
METRICS_PATH = os.path.join(OUTPUTS_DIR, "metrics.json")
DB_PATH = os.path.join("data", "sales.db")


def _total_historical_revenue(db_path: str = DB_PATH) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT SUM(revenue), COUNT(*) FROM fact_sales")
        total, rows = cur.fetchone()
        cur.execute(
            "SELECT category, SUM(revenue) FROM fact_sales GROUP BY category ORDER BY category"
        )
        per_cat = {c: round(r, 2) for c, r in cur.fetchall()}
    finally:
        conn.close()
    return {"total": round(total, 2), "rows": rows, "per_category": per_cat}


def main() -> dict:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    print("[1/5] Generating synthetic raw sales data ...")
    raw = generate()
    print(f"      raw rows (incl. dirty): {len(raw):,}")

    print("[2/5] Running ETL (clean -> validate -> load SQLite) ...")
    report = run_etl()
    print(f"      clean rows loaded: {report.final_rows:,}")

    print("[3/5] Forecasting monthly revenue per category ...")
    results = run_forecast(horizon=DEFAULT_HORIZON)
    # Report the engine that actually produced the forecasts (Prophet can import
    # but fall back at runtime if its Stan backend / cmdstan is unavailable).
    engine = next(iter(results.values())).engine if results else "unknown"
    print(f"      forecast engine: {engine}")

    print("[4/5] Building charts ...")
    chart_paths = build_charts(results)
    print(f"      charts written: {len(chart_paths)}")

    print("[5/5] Writing Power BI exports ...")
    export_paths = run_export()
    print(f"      exports written: {len(export_paths)}")

    # ---- Metrics ----
    rev = _total_historical_revenue()
    per_cat_mape = {
        cat: (round(cf.mape, 2) if cf.mape is not None else None)
        for cat, cf in sorted(results.items())
    }
    mape_values = [v for v in per_cat_mape.values() if v is not None]
    metrics = {
        "forecast_engine": engine,
        "forecast_horizon_months": DEFAULT_HORIZON,
        "categories": sorted(results.keys()),
        "etl": report.to_dict(),
        "total_historical_revenue": rev["total"],
        "historical_rows": rev["rows"],
        "revenue_per_category": rev["per_category"],
        "backtest_mape_per_category_pct": per_cat_mape,
        "backtest_mape_mean_pct": round(sum(mape_values) / len(mape_values), 2)
        if mape_values else None,
        "artifacts": {
            "charts": chart_paths,
            "powerbi_exports": export_paths,
        },
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"\nWrote metrics -> {METRICS_PATH}")
    print(f"Total historical revenue: {rev['total']:,.2f}")
    print(f"Mean backtest MAPE: {metrics['backtest_mape_mean_pct']}%")
    return metrics


if __name__ == "__main__":
    main()
