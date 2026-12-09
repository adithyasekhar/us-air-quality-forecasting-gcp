#!/usr/bin/env bash
# One-time: create a GCS bucket + BigQuery dataset and load the cleaned PM2.5 table.
# Usage: PROJECT=my-gcp-project ./gcp/setup.sh      (run from the repo root after src/prepare.py)
set -euo pipefail
PROJECT=${PROJECT:?set PROJECT to your GCP project id}
DATASET=${DATASET:-air_quality}
LOCATION=${LOCATION:-US}
BUCKET=${BUCKET:-${PROJECT}-air-quality}

gcloud config set project "$PROJECT"
gcloud services enable bigquery.googleapis.com storage.googleapis.com
gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://$BUCKET" --location="$LOCATION" --uniform-bucket-level-access
gcloud storage cp data/pm25_site_daily.csv.gz "gs://$BUCKET/raw/"
bq --location="$LOCATION" show "$PROJECT:$DATASET" >/dev/null 2>&1 || bq --location="$LOCATION" mk -d "$PROJECT:$DATASET"
bq load --replace --source_format=CSV --skip_leading_rows=1 \
  "$PROJECT:$DATASET.pm25_site_daily" "gs://$BUCKET/raw/pm25_site_daily.csv.gz" \
  site_id:STRING,date:DATE,pm25:FLOAT,lat:FLOAT,lon:FLOAT,state:STRING,county:STRING,cbsa:STRING,site_name:STRING
bq query --use_legacy_sql=false "SELECT COUNT(*) rows, COUNT(DISTINCT site_id) sites FROM \`$PROJECT.$DATASET.pm25_site_daily\`"
