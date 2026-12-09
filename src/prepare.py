"""Condense EPA AQS daily PM2.5 files (parameter 88101) to one value per site per day.

Input:  daily_88101_<year>.csv from https://aqs.epa.gov/aqsweb/airdata/download_files.html
Output: data/pm25_site_daily.parquet  (~1/20th the size; same table is loaded to BigQuery)

    python src/prepare.py --raw-dir ../../data/epa
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLS = {
    "State Code": "state_code", "County Code": "county_code", "Site Num": "site_num",
    "Latitude": "lat", "Longitude": "lon", "Date Local": "date", "Event Type": "event_type",
    "Observation Percent": "obs_pct", "Arithmetic Mean": "pm25", "State Name": "state",
    "County Name": "county", "CBSA Name": "cbsa", "Local Site Name": "site_name",
}


def load_year(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=list(COLS), dtype={"State Code": str, "County Code": str, "Site Num": str},
                     low_memory=False).rename(columns=COLS)
    # "Excluded" rows are duplicates with exceptional events (e.g. wildfire smoke) removed by the
    # agency; keeping "None"/"Included" retains the air people actually breathed.
    df = df[(df["event_type"] != "Excluded") & (df["obs_pct"] >= 75)]
    df["site_id"] = df["state_code"] + "-" + df["county_code"] + "-" + df["site_num"]
    # Several monitors (POCs) and averaging standards report the same site-day: average them.
    daily = df.groupby(["site_id", "date"], as_index=False)["pm25"].mean()
    meta = df.drop_duplicates("site_id")[["site_id", "lat", "lon", "state", "county", "cbsa", "site_name"]]
    return daily.merge(meta, on="site_id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="../../data/epa")
    ap.add_argument("--out", default="data/pm25_site_daily.parquet")
    args = ap.parse_args()
    frames = []
    for f in sorted(Path(args.raw_dir).glob("daily_88101_*.csv")):
        d = load_year(f)
        print(f"{f.name}: {len(d):,} site-days, {d.site_id.nunique():,} sites")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df["pm25"] = df["pm25"].clip(lower=0)
    # metadata can differ slightly across years; keep the latest per site
    meta = df.sort_values("date").drop_duplicates("site_id", keep="last")[["site_id", "lat", "lon", "state", "county", "cbsa", "site_name"]]
    df = df.drop(columns=meta.columns.drop("site_id")).merge(meta, on="site_id")
    df = df.drop_duplicates(["site_id", "date"]).sort_values(["site_id", "date"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    df.to_csv(Path(args.out).with_suffix(".csv.gz"), index=False)  # for the BigQuery load
    print(f"total: {len(df):,} rows, {df.site_id.nunique():,} sites, {df.date.min().date()} to {df.date.max().date()}")


if __name__ == "__main__":
    main()
