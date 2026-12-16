-- BigQuery ML boosted-tree regressor on log1p(PM2.5). Train 2019-2022, early-stop on 2023.
-- Trained on a fixed 30% sample of monitors to limit cost (still ~52 GB processed: BigQuery ML bills
-- boosted trees per iteration). 2024 is untouched.
CREATE OR REPLACE MODEL `${PROJECT}.${DATASET}.pm25_next_day_bt`
OPTIONS (
  model_type = 'BOOSTED_TREE_REGRESSOR',
  input_label_cols = ['label'],
  data_split_method = 'CUSTOM', data_split_col = 'is_eval',
  max_iterations = 60, learn_rate = 0.1, max_tree_depth = 8,
  subsample = 0.8, early_stop = TRUE, min_rel_progress = 0.001
) AS
SELECT
  LN(1 + pm25) AS label, year = 2023 AS is_eval,
  lag1, lag2, lag3, lag7, roll3_mean, roll7_mean, roll14_mean, roll30_mean, roll7_std, roll7_max,
  lag1 - lag2 AS delta1, state_mean, state_max, site_clim, doy_sin, doy_cos, dow, lat, lon
FROM `${PROJECT}.${DATASET}.pm25_features`
WHERE year <= 2023 AND lag1 IS NOT NULL
  AND MOD(ABS(FARM_FINGERPRINT(site_id)), 10) < 3
