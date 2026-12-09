-- Evaluate on every monitor in held-out 2024, against the persistence baseline.
SELECT
  COUNT(*) AS test_rows,
  ROUND(AVG(ABS(EXP(predicted_label) - 1 - pm25)), 3) AS mae_bqml,
  ROUND(AVG(ABS(lag1 - pm25)), 3) AS mae_persistence,
  ROUND(100 * (1 - AVG(ABS(EXP(predicted_label) - 1 - pm25)) / AVG(ABS(lag1 - pm25))), 1) AS pct_better
FROM ML.PREDICT(
  MODEL `${PROJECT}.${DATASET}.pm25_next_day_bt`,
  (SELECT *, lag1 - lag2 AS delta1 FROM `${PROJECT}.${DATASET}.pm25_features`
   WHERE year = 2024 AND lag1 IS NOT NULL))
