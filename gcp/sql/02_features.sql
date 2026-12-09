-- Next-day forecasting features built with window functions. RANGE windows over UNIX_DATE make
-- "1 PRECEDING" mean exactly yesterday, so gaps in sampling become NULLs (not wrong lags).
CREATE OR REPLACE TABLE `${PROJECT}.${DATASET}.pm25_features` AS
WITH base AS (
  SELECT *, UNIX_DATE(date) AS d FROM `${PROJECT}.${DATASET}.pm25_site_daily`
), state_daily AS (
  SELECT state, d + 1 AS d, AVG(pm25) AS state_mean, MAX(pm25) AS state_max  -- yesterday, statewide
  FROM base GROUP BY state, d
), clim AS (
  SELECT site_id, EXTRACT(MONTH FROM date) AS m, AVG(pm25) AS site_clim
  FROM base WHERE EXTRACT(YEAR FROM date) <= 2022 GROUP BY site_id, m
)
SELECT
  b.site_id, b.date, EXTRACT(YEAR FROM b.date) AS year, b.pm25, b.lat, b.lon,
  MAX(b.pm25) OVER (w RANGE BETWEEN 1 PRECEDING AND 1 PRECEDING) AS lag1,
  MAX(b.pm25) OVER (w RANGE BETWEEN 2 PRECEDING AND 2 PRECEDING) AS lag2,
  MAX(b.pm25) OVER (w RANGE BETWEEN 3 PRECEDING AND 3 PRECEDING) AS lag3,
  MAX(b.pm25) OVER (w RANGE BETWEEN 7 PRECEDING AND 7 PRECEDING) AS lag7,
  AVG(b.pm25) OVER (w RANGE BETWEEN 3 PRECEDING AND 1 PRECEDING) AS roll3_mean,
  AVG(b.pm25) OVER (w RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING) AS roll7_mean,
  AVG(b.pm25) OVER (w RANGE BETWEEN 14 PRECEDING AND 1 PRECEDING) AS roll14_mean,
  AVG(b.pm25) OVER (w RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING) AS roll30_mean,
  STDDEV(b.pm25) OVER (w RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING) AS roll7_std,
  MAX(b.pm25) OVER (w RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING) AS roll7_max,
  s.state_mean, s.state_max, c.site_clim,
  SIN(2 * ACOS(-1) * EXTRACT(DAYOFYEAR FROM b.date) / 365.25) AS doy_sin,
  COS(2 * ACOS(-1) * EXTRACT(DAYOFYEAR FROM b.date) / 365.25) AS doy_cos,
  EXTRACT(DAYOFWEEK FROM b.date) AS dow
FROM base b
LEFT JOIN state_daily s ON s.state = b.state AND s.d = b.d
LEFT JOIN clim c ON c.site_id = b.site_id AND c.m = EXTRACT(MONTH FROM b.date)
WINDOW w AS (PARTITION BY b.site_id ORDER BY b.d)
