-- Score the 31-day December 2024 forecast per metro: MAE and 95% interval coverage.
WITH fc AS (
  SELECT cbsa, DATE(forecast_timestamp) AS date, forecast_value,
         prediction_interval_lower_bound AS lo, prediction_interval_upper_bound AS hi
  FROM ML.FORECAST(MODEL `${PROJECT}.${DATASET}.pm25_metro_arima`, STRUCT(31 AS horizon, 0.95 AS confidence_level))
), actual AS (
  SELECT cbsa, date, AVG(pm25) AS pm25
  FROM `${PROJECT}.${DATASET}.pm25_site_daily`
  WHERE date BETWEEN '2024-12-01' AND '2024-12-31' GROUP BY cbsa, date
)
SELECT cbsa, COUNT(*) AS days,
       ROUND(AVG(ABS(forecast_value - pm25)), 2) AS mae,
       ROUND(AVG(pm25), 2) AS actual_mean,
       ROUND(100 * COUNTIF(pm25 BETWEEN lo AND hi) / COUNT(*), 1) AS pct_in_95_interval
FROM fc JOIN actual USING (cbsa, date)
GROUP BY cbsa ORDER BY mae
