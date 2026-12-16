"""Run the BigQuery / BigQuery ML pipeline in gcp/sql and save every result.

    pip install google-cloud-bigquery db-dtypes
    python gcp/run_bigquery.py --project my-gcp-project [--dry-run]

--dry-run prints the bytes each statement would scan without running anything.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from google.cloud import bigquery

SQL_DIR = Path(__file__).parent / "sql"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--dataset", default="air_quality")
    ap.add_argument("--only", nargs="*", help="run only these file prefixes, e.g. 01 04")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    client = bigquery.Client(project=args.project)
    out, total_billed = {}, 0
    for f in sorted(SQL_DIR.glob("*.sql")):
        if args.only and f.name[:2] not in args.only:
            continue
        sql = f.read_text().replace("${PROJECT}", args.project).replace("${DATASET}", args.dataset)
        cfg = bigquery.QueryJobConfig(dry_run=args.dry_run, use_query_cache=False)
        job = client.query(sql, job_config=cfg)
        if args.dry_run:
            print(f"{f.name}: would process {job.total_bytes_processed / 1e9:.3f} GB")
            continue
        rows = [dict(r) for r in job.result()]
        billed = job.total_bytes_billed or 0
        total_billed += billed
        print(f"{f.name}: done, billed {billed / 1e9:.3f} GB, {len(rows)} rows")
        out[f.stem] = {"bytes_billed": billed, "rows": rows}
    if not args.dry_run:
        rep = Path(__file__).parents[1] / "reports" / "bigquery_results.json"
        merged = json.loads(rep.read_text()) if rep.exists() else {}
        merged.update(out)
        rep.write_text(json.dumps(merged, indent=2, default=str))
        print(f"total billed {total_billed / 1e9:.3f} GB -> {rep}")


if __name__ == "__main__":
    main()
