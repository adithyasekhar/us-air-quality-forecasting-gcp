-- Approximate annual design value (3-year mean of annual means, 2022-2024) per monitor,
-- compared with EPA's 2024 annual PM2.5 standard (9.0 ug/m3) and the previous one (12.0).
WITH annual AS (
  SELECT site_id, EXTRACT(YEAR FROM date) AS yr, AVG(pm25) AS annual_mean, COUNT(*) AS n
  FROM `${PROJECT}.${DATASET}.pm25_site_daily`
  WHERE EXTRACT(YEAR FROM date) BETWEEN 2022 AND 2024
  GROUP BY site_id, yr
  HAVING n >= 100
), dv AS (
  SELECT site_id, AVG(annual_mean) AS design_value
  FROM annual GROUP BY site_id HAVING COUNT(*) = 3
), sites AS (
  SELECT DISTINCT site_id, state, cbsa FROM `${PROJECT}.${DATASET}.pm25_site_daily`
  WHERE state != 'Country Of Mexico'  -- EPA border monitors located in Mexico
)
SELECT
  COUNT(*) AS monitors,
  COUNTIF(design_value > 9.0) AS above_new_standard,
  COUNTIF(design_value > 12.0) AS above_old_standard,
  ROUND(100 * COUNTIF(design_value > 9.0) / COUNT(*), 1) AS pct_above_new,
  ARRAY_AGG(STRUCT(cbsa, ROUND(design_value, 2) AS dv) ORDER BY design_value DESC LIMIT 10) AS worst_monitors
FROM dv JOIN sites USING (site_id)
