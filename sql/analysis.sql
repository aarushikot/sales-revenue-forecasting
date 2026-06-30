-- Analysis queries over fact_sales (SQLite dialect).
-- These mirror the aggregations used by src/forecast.py and the BI exports.

-- 1. Monthly revenue per category --------------------------------------------
--    Month is truncated to the first day of the month for clean grouping.
SELECT
    substr(date, 1, 7) || '-01'  AS month,
    category,
    SUM(revenue)                 AS monthly_revenue,
    SUM(units)                   AS monthly_units
FROM fact_sales
GROUP BY month, category
ORDER BY month, category;


-- 2. Year-over-Year (YoY) revenue growth per category ------------------------
--    Compares each calendar year's revenue to the prior year.
WITH yearly AS (
    SELECT
        substr(date, 1, 4) AS yr,
        category,
        SUM(revenue)       AS revenue
    FROM fact_sales
    GROUP BY yr, category
)
SELECT
    cur.category,
    cur.yr                                                AS year,
    cur.revenue                                           AS revenue,
    prev.revenue                                          AS prev_year_revenue,
    ROUND(100.0 * (cur.revenue - prev.revenue)
          / NULLIF(prev.revenue, 0), 2)                   AS yoy_growth_pct
FROM yearly cur
LEFT JOIN yearly prev
       ON prev.category = cur.category
      AND CAST(prev.yr AS INTEGER) = CAST(cur.yr AS INTEGER) - 1
ORDER BY cur.category, cur.yr;


-- 3. Top category by total revenue -------------------------------------------
SELECT
    category,
    SUM(revenue) AS total_revenue
FROM fact_sales
GROUP BY category
ORDER BY total_revenue DESC
LIMIT 1;
