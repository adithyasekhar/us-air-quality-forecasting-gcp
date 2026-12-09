"""Exploratory analysis of US PM2.5, 2019-2024.

Questions:
  1. How has fine-particle pollution changed nationally, and where do wildfire smoke episodes show up?
  2. Which places would miss EPA's tightened annual standard (9.0 ug/m3, Feb 2024; previously 12.0)?
  3. Who gets the most "Unhealthy" air days?

    python src/analyze.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG, REP = Path("figures"), Path("reports")
FIG.mkdir(exist_ok=True); REP.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, ORANGE, RED, GREY = "#2563eb", "#ea580c", "#dc2626", "#9ca3af"
NEW_STD, OLD_STD = 9.0, 12.0
# 2024 AQI breakpoints for 24-h PM2.5 (ug/m3)
AQI_BINS = [-0.1, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
AQI_NAMES = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous"]


def save(name: str) -> None:
    plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.close()


def national_trend(df: pd.DataFrame) -> dict:
    daily = df.groupby("date")["pm25"].agg(median="median", p95=lambda s: s.quantile(0.95))
    roll = daily.rolling(7, center=True).mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(roll.index, roll["p95"], color=ORANGE, lw=1, label="95th percentile across monitors (7-day avg)")
    ax.plot(roll.index, roll["median"], color=BLUE, lw=1.4, label="Median monitor (7-day avg)")
    ax.axhline(NEW_STD, color=GREY, ls="--", lw=1)
    ax.text(roll.index[5], NEW_STD + 0.6, "Annual standard (9.0)", color="#6b7280", fontsize=8)
    events = {"2020-09-12": "West Coast\nwildfires", "2021-07-21": "2021 Western\n& Canadian fires",
              "2023-06-07": "Canadian smoke\nreaches NYC", "2024-07-04": "July 4th\nfireworks"}
    peaks = {}
    for d, label in events.items():
        d = pd.Timestamp(d)
        y = roll.loc[d - pd.Timedelta(days=4): d + pd.Timedelta(days=4), "p95"].max()
        peaks[label.replace("\n", " ")] = round(float(daily.loc[d - pd.Timedelta(days=4): d + pd.Timedelta(days=4), "p95"].max()), 1)
        ax.annotate(label, (d, y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set(ylabel="PM2.5 (ug/m3)", title="US fine-particle pollution 2019-2024: steady baseline, sharp smoke spikes")
    ax.legend(frameon=False, loc="upper right"); ax.set_ylim(0, roll["p95"].max() * 1.3)
    save("national_trend.png")
    yearly = df.groupby(df.date.dt.year)["pm25"].median().round(2).to_dict()
    return {"median_by_year": yearly, "p95_peak_during_events": peaks}


def standard_attainment(df: pd.DataFrame) -> dict:
    """Approximate the annual design value: 3-year mean (2022-2024) of each site's annual mean.

    Simplified versus EPA's official method (no quarterly completeness weighting), so treat it as
    a screening estimate, not a regulatory determination.
    """
    recent = df[df.date.dt.year.between(2022, 2024)]
    annual = recent.groupby(["site_id", recent.date.dt.year])["pm25"].agg(["mean", "size"]).reset_index()
    annual = annual[annual["size"] >= 100]  # roughly 1-in-3-day sampling or better
    dv = annual.groupby("site_id").filter(lambda g: len(g) == 3).groupby("site_id")["mean"].mean().rename("dv")
    meta = df.drop_duplicates("site_id").set_index("site_id")[["lat", "lon", "state", "county", "cbsa", "site_name"]]
    sites = meta.join(dv, how="inner")
    sites = sites[sites.state != "Country Of Mexico"]  # US monitors only
    above_new, above_old = (sites.dv > NEW_STD).sum(), (sites.dv > OLD_STD).sum()

    cbsa = sites.dropna(subset=["cbsa"]).groupby("cbsa")["dv"].max().sort_values(ascending=False)
    top = cbsa.head(15)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    conus = sites[(sites.lon > -125) & (sites.lon < -66) & (sites.lat > 24) & (sites.lat < 50)]
    for mask, color, label in [(conus.dv <= NEW_STD, BLUE, "Meets 9.0"),
                               ((conus.dv > NEW_STD) & (conus.dv <= OLD_STD), ORANGE, "Fails new 9.0, met old 12.0"),
                               (conus.dv > OLD_STD, RED, "Fails both")]:
        axes[0].scatter(conus.lon[mask], conus.lat[mask], s=14, color=color, alpha=0.8, label=f"{label} ({mask.sum()})")
    axes[0].set(title="Monitors vs. the 2024 annual PM2.5 standard (2022-24 avg)", xlabel="Longitude", ylabel="Latitude")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8); axes[0].set_aspect(1.25)
    axes[1].barh([c.split(",")[0][:28] + "," + c.split(",")[-1] for c in top.index[::-1]], top.values[::-1],
                 color=[RED if v > OLD_STD else ORANGE for v in top.values[::-1]])
    axes[1].axvline(NEW_STD, color="k", ls="--", lw=1); axes[1].set(title="Highest metro areas (worst monitor)", xlabel="ug/m3")
    save("standard_attainment.png")
    by_state = sites[sites.state != "Country Of Mexico"].assign(fail=lambda s: s.dv > NEW_STD).groupby("state")["fail"].sum().sort_values(ascending=False)
    return {"sites_with_3yr_avg": int(len(sites)), "above_new_9": int(above_new), "above_old_12": int(above_old),
            "pct_above_new": round(100 * above_new / len(sites), 1),
            "top_metros": {k: round(v, 2) for k, v in top.items()},
            "states_most_failing_sites": by_state.head(8).astype(int).to_dict()}


def unhealthy_days(df: pd.DataFrame) -> dict:
    df = df.assign(cat=pd.cut(df.pm25, AQI_BINS, labels=AQI_NAMES), year=df.date.dt.year)
    df = df[df.state != "Country Of Mexico"]  # EPA border monitors located in Mexico
    bad = df[df.cat.isin(AQI_NAMES[3:])]
    per_year = bad.groupby("year").size()
    state = (bad.groupby("state").size() / df.groupby("state").size() * 1000).dropna().sort_values(ascending=False).head(12)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar(per_year.index.astype(str), per_year.values, color=RED)
    axes[0].set(title="Monitor-days rated Unhealthy or worse (AQI)", ylabel="site-days")
    axes[1].barh(state.index[::-1], state.values[::-1], color=RED)
    axes[1].set(title="Unhealthy-or-worse days per 1,000 monitor-days, by state", xlabel="rate")
    save("unhealthy_days.png")

    month = df.groupby([df.date.dt.year.rename("year"), df.date.dt.month.rename("month")])["pm25"].quantile(0.9).unstack()
    plt.figure(figsize=(9, 3.2))
    plt.imshow(month.values, aspect="auto", cmap="YlOrRd")
    plt.yticks(range(len(month)), month.index); plt.xticks(range(12), list("JFMAMJJASOND"))
    plt.colorbar(label="90th pct PM2.5"); plt.title("Seasonality: smoke season (Jun-Sep) and winter inversions")
    save("seasonality_heatmap.png")
    return {"unhealthy_or_worse_site_days_by_year": per_year.astype(int).to_dict(),
            "worst_states_per_1000_site_days": state.round(2).to_dict()}


def main() -> None:
    df = pd.read_parquet("data/pm25_site_daily.parquet")
    out = {"rows": len(df), "sites": int(df.site_id.nunique()),
           "trend": national_trend(df), "attainment": standard_attainment(df), "unhealthy": unhealthy_days(df)}
    (REP / "analysis.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
