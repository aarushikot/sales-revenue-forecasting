-- Schema for the cleaned sales fact table loaded by src/etl.py.
-- SQLite dialect. The ETL replaces the table contents on each run.

DROP TABLE IF EXISTS fact_sales;

CREATE TABLE fact_sales (
    date        TEXT    NOT NULL,   -- ISO date 'YYYY-MM-DD'
    category    TEXT    NOT NULL,   -- canonical: Electronics | Apparel | Home & Kitchen
    units       INTEGER NOT NULL,   -- units sold (>= 0)
    unit_price  REAL    NOT NULL,   -- price per unit (> 0)
    revenue     REAL    NOT NULL    -- units * unit_price (recomputed in ETL)
);

CREATE INDEX IF NOT EXISTS idx_fact_sales_date     ON fact_sales (date);
CREATE INDEX IF NOT EXISTS idx_fact_sales_category ON fact_sales (category);
