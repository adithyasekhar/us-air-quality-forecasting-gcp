"""Load data/pm25_site_daily.csv.gz straight into BigQuery from this machine (no gcloud CLI or bucket needed).

    gcloud auth application-default login
    python gcp/load_to_bigquery.py --project my-gcp-project

Works in the free BigQuery sandbox (no billing account): tables then expire after 60 days.
"""
import argparse

from google.cloud import bigquery

SCHEMA = [("site_id", "STRING"), ("date", "DATE"), ("pm25", "FLOAT"), ("lat", "FLOAT"), ("lon", "FLOAT"),
          ("state", "STRING"), ("county", "STRING"), ("cbsa", "STRING"), ("site_name", "STRING")]

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--dataset", default="air_quality")
ap.add_argument("--file", default="data/pm25_site_daily.csv.gz")
args = ap.parse_args()

client = bigquery.Client(project=args.project)
ds = bigquery.Dataset(f"{args.project}.{args.dataset}")
ds.location = "US"
client.create_dataset(ds, exists_ok=True)
cfg = bigquery.LoadJobConfig(source_format=bigquery.SourceFormat.CSV, skip_leading_rows=1,
                             schema=[bigquery.SchemaField(n, t) for n, t in SCHEMA],
                             write_disposition="WRITE_TRUNCATE")
table = f"{args.project}.{args.dataset}.pm25_site_daily"
with open(args.file, "rb") as f:
    client.load_table_from_file(f, table, job_config=cfg).result()
t = client.get_table(table)
print(f"loaded {t.num_rows:,} rows ({t.num_bytes / 1e6:.0f} MB) into {table}")
