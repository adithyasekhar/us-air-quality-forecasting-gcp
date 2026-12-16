# US Air Quality: PM2.5 Analysis and Next-Day Forecasting on Google BigQuery

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![BigQuery](https://img.shields.io/badge/Google%20Cloud-BigQuery%20%2B%20BigQuery%20ML-4285F4?logo=googlecloud&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-forecasting-orange)
![Data](https://img.shields.io/badge/data-EPA%20AQS%201.7M%20site--days-2ea44f)

Fine particulate matter (PM2.5) is the air pollutant most strongly linked to premature death. In February 2024
the EPA tightened the annual PM2.5 standard from **12.0 to 9.0 µg/m³**. This project analyses **1.73 million
daily readings from 1,181 EPA monitors (2019-2024)** to answer three questions:

1. **Who would miss the new standard?**
2. **How much do wildfire smoke episodes matter?**
3. **Can we forecast tomorrow's PM2.5 at every monitor**, and where does that break down?

The analysis and models run locally in Python, and the same pipeline is reproduced in **Google BigQuery** with SQL
window-function features, a **BigQuery ML boosted-tree** forecaster and per-metro **ARIMA_PLUS** time-series models.

## Key findings

### 1. About 1 in 5 US monitors would fail the new standard, versus 1 in 50 under the old one

![Attainment map](figures/standard_attainment.png)

| | Monitors (3-year avg, 2022-24) | Above 9.0 (new) | Above 12.0 (old) |
|---|---|---|---|
| US monitors with complete data | 892 | **193 (21.6%)** | 17 (1.9%) |

- California (38 monitors), Texas (30), Ohio (16), Georgia (15) and Indiana (13) have the most monitors above
  9.0.
- The worst metro areas are California's San Joaquin Valley (Bakersfield, Fresno, Visalia, Hanford), inland
  Southern California, and Brownsville and Houston in Texas.
- *Method note:* this is a screening estimate (3-year mean of annual means). EPA's official design values add
  quarterly completeness rules and can exclude wildfire "exceptional events", so smoke-affected places like
  Eugene, OR may come out lower officially.

### 2. Baseline pollution is flat; smoke spikes are what's changing

![National trend](figures/national_trend.png)

- The median monitor sits around **6-7 µg/m³ every year**. The extremes are driven by smoke: the 95th-percentile
  monitor peaked at **136 µg/m³** during the September 2020 West Coast fires and **124 µg/m³** when Canadian
  smoke blanketed the Northeast in June 2023.
- **Monitor-days rated "Unhealthy" or worse** on the AQI: 63 in 2019, then **1,247 in 2020** and **1,056 in 2023**,
  about 20x a normal year.
- Per 1,000 monitor-days, **Alaska, Oregon, Idaho, Nevada and Washington** have the most unhealthy days.

![Unhealthy days](figures/unhealthy_days.png)
![Seasonality](figures/seasonality_heatmap.png)

### 3. Next-day forecasting: 10% better than persistence, but smoke onset needs weather data

Strict time split: **train 2019-2022 (970k rows) → early-stop on 2023 → test on all of 2024 (315k rows)**.

| Model (2024 held out) | MAE (µg/m³) | RMSE | R² | AQI category accuracy |
|---|---|---|---|---|
| Site-month climatology | 3.24 | 5.33 | 0.05 | 71.8% |
| 7-day mean | 2.84 | 4.79 | 0.23 | 76.0% |
| Persistence (tomorrow = today) | 2.47 | 4.33 | 0.37 | 81.4% |
| **XGBoost** (lags, rolling stats, statewide signal, seasonality) | **2.21** | **4.06** | **0.45** | **82.5%** |

![Forecast MAE](figures/forecast_mae.png)
![Feature importance](figures/forecast_feature_importance.png)

**Where it breaks down, reported honestly:**

![Winter inversion example](figures/forecast_example.png)

- In **sustained episodes** (Bakersfield's December 2024 inversion above), the model is pulled towards normal
  levels and under-predicts the peak. Persistence does better on those days.
- Fire and smoke **onset** is essentially unpredictable from monitor history alone. A separate "unhealthy for
  sensitive groups tomorrow" classifier caught **40% of 995 such days at 39% precision**, no better than
  persistence (39% / 39%).

![Failure case](figures/forecast_failure_case.png)

The failure case is a monitor in Lynn, MA, where PM2.5 jumped to 834 µg/m³ on 10 November 2024, most likely smoke from the brush fires that burned nearby during that autumn's drought. No model
using yesterday's readings can see that coming. The clear next step is adding meteorology and smoke-plume
forecasts (NOAA HRRR-Smoke, wind and boundary-layer height), which is where operational air-quality forecasts
get their skill.

## Google Cloud architecture

```mermaid
flowchart LR
    A[EPA AQS daily files<br/>6 years, 1.7 GB CSV] -->|src/prepare.py| B[Cleaned site-day table<br/>1.73M rows]
    B -->|gcloud storage cp| C[(Cloud Storage)]
    C -->|bq load| D[(BigQuery<br/>air_quality.pm25_site_daily)]
    D --> E[SQL: design values<br/>01_sites_above_standard]
    D --> F[SQL window functions<br/>02_features]
    F --> G[BigQuery ML<br/>BOOSTED_TREE_REGRESSOR]
    D --> H[BigQuery ML<br/>ARIMA_PLUS per metro]
    G --> I[ML.PREDICT / evaluate on 2024]
    H --> J[ML.FORECAST Dec 2024<br/>vs. actuals]
```

| Step | File | What it does |
|---|---|---|
| Load | `gcp/setup.sh` or `gcp/load_to_bigquery.py` | Creates the dataset and loads 1.73M rows with an explicit schema |
| Analysis | `gcp/sql/01_sites_above_standard.sql` | Design values and attainment counts, entirely in SQL |
| Features | `gcp/sql/02_features.sql` | Lags and rolling stats via `RANGE` windows over `UNIX_DATE`, so sampling gaps become NULLs instead of wrong lags |
| Model | `gcp/sql/03_bqml_train.sql` | BigQuery ML boosted trees on `log1p(PM2.5)`, custom 2023 eval split |
| Evaluate | `gcp/sql/04_bqml_evaluate.sql` | 2024 MAE vs. persistence via `ML.PREDICT` |
| Time series | `gcp/sql/05_arima_train.sql`, `06_arima_evaluate.sql` | ARIMA_PLUS for 25 metros (US holidays, spike cleaning), scored on December 2024 |

### Results from BigQuery (run on Google Cloud, December 2026)

| Step | Result |
|---|---|
| `01_sites_above_standard.sql` | **892 monitors, 193 above 9.0 (21.6%), 17 above 12.0**. Matches the Python analysis exactly |
| `03`/`04` BigQuery ML boosted trees | Next-day MAE **2.23 µg/m³ vs. 2.47 for persistence (9.5% better)** on all 314,561 held-out 2024 rows. Close to the local XGBoost (2.21) despite training on only 30% of monitors |
| `05`/`06` ARIMA_PLUS, 25 metros | 31-day December 2024 forecasts: median MAE **3.1 µg/m³**. Best: Honolulu (1.3), Salinas CA (1.5). Worst: the San Joaquin Valley (Hanford 12.7, Modesto 11.3, Fresno 10.5), where winter inversions build up |
| ARIMA_PLUS 95% intervals | Median coverage **77%**, not 95%. The intervals are too narrow in inversion season, another sign that weather-driven episodes need weather inputs |

Raw outputs, including bytes billed per statement: [`reports/bigquery_results.json`](reports/bigquery_results.json).

## Run it

```bash
pip install -r requirements.txt
# EPA files: https://aqs.epa.gov/aqsweb/airdata/download_files.html  (Daily PM2.5 FRM/FEM, code 88101, 2019-2024)
python src/prepare.py --raw-dir path/to/epa      # -> data/pm25_site_daily.parquet (+ .csv.gz for BigQuery)
python src/analyze.py                            # findings 1-2 -> figures/, reports/analysis.json
python src/forecast.py                           # finding 3   -> figures/, reports/forecast_metrics.json

# Google Cloud
gcloud auth login && gcloud auth application-default login
PROJECT=your-project ./gcp/setup.sh                            # via Cloud Storage + bq CLI, or:
python gcp/load_to_bigquery.py --project your-project          # direct upload, works in the free sandbox
python gcp/run_bigquery.py --project your-project --dry-run   # see bytes scanned first
python gcp/run_bigquery.py --project your-project
```

**Cost (measured):** loading and all analysis SQL scanned **0.2 GB**, well inside BigQuery's free 1 TB of
queries a month. The ARIMA_PLUS models processed 0.8 GB. **The boosted-tree model processed 52 GB**, even on a 30%
monitor sample, because BigQuery ML bills boosted trees per training iteration. This project ran in the free
**BigQuery sandbox** (no billing account), so it cost $0. On a billed project, that one statement would exceed
the 10 GB monthly free allowance for CREATE MODEL. Use the `--dry-run` flag and check BigQuery ML pricing first.

## Data

US EPA Air Quality System (AQS) pre-generated daily summary files, parameter 88101 (PM2.5 Local Conditions),
2019-2024. Public domain. AQI categories use EPA's May 2024 PM2.5 breakpoints.
