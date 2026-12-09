-- ARIMA_PLUS: one seasonal model per metro area (daily metro-average PM2.5), trained through
-- Nov 2024 so December 2024 can be scored against what actually happened.
CREATE OR REPLACE MODEL `${PROJECT}.${DATASET}.pm25_metro_arima`
OPTIONS (
  model_type = 'ARIMA_PLUS', time_series_timestamp_col = 'date', time_series_data_col = 'pm25',
  time_series_id_col = 'cbsa', horizon = 31, auto_arima = TRUE, data_frequency = 'DAILY',
  holiday_region = 'US', clean_spikes_and_dips = TRUE
) AS
WITH metro AS (
  SELECT cbsa, date, AVG(pm25) AS pm25
  FROM `${PROJECT}.${DATASET}.pm25_site_daily`
  WHERE cbsa IS NOT NULL AND date < '2024-12-01'
  GROUP BY cbsa, date
), top AS (  -- the 25 metros with the most complete daily records
  SELECT cbsa FROM metro GROUP BY cbsa ORDER BY COUNT(*) DESC LIMIT 25
)
SELECT * FROM metro WHERE cbsa IN (SELECT cbsa FROM top)
