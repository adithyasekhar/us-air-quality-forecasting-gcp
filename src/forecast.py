"""Next-day PM2.5 forecasting at every US monitor.

Train 2019-2022, validate (early stopping) 2023, test 2024 - a strict time-based split.
Compares XGBoost on lag/rolling/regional features against three standard baselines.

    python src/forecast.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

FIG, REP = Path("figures"), Path("reports")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, ORANGE, GREY, RED = "#2563eb", "#ea580c", "#9ca3af", "#dc2626"
AQI_BINS = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
USG = 35.5  # "Unhealthy for Sensitive Groups" begins here (24-h PM2.5, 2024 AQI)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # Reindex each site to a full daily calendar so a lag of k rows == k days (missing days -> NaN).
    full = []
    for sid, g in df.groupby("site_id", sort=False):
        g = g.set_index("date")[["pm25"]].asfreq("D")
        g["site_id"] = sid
        full.append(g)
    d = pd.concat(full).reset_index()
    d = d.merge(df.drop_duplicates("site_id")[["site_id", "lat", "lon", "state", "cbsa"]], on="site_id")
    d = d.sort_values(["site_id", "date"])
    s = d.groupby("site_id")["pm25"]
    for k in (1, 2, 3, 7):
        d[f"lag{k}"] = s.shift(k)
    shifted = s.shift(1)
    g1 = shifted.groupby(d["site_id"])
    for w in (3, 7, 14, 30):
        d[f"roll{w}_mean"] = g1.transform(lambda x: x.rolling(w, min_periods=max(1, w // 3)).mean())
    d["roll7_std"] = g1.transform(lambda x: x.rolling(7, min_periods=3).std())
    d["roll7_max"] = g1.transform(lambda x: x.rolling(7, min_periods=3).max())
    d["delta1"] = d["lag1"] - d["lag2"]
    # Regional signal: yesterday's state-wide mean and max (captures smoke plumes moving in)
    st = d.groupby(["state", "date"])["pm25"].agg(state_mean="mean", state_max="max").reset_index()
    st["date"] = st["date"] + pd.Timedelta(days=1)
    d = d.merge(st, on=["state", "date"], how="left")
    nat = d.groupby("date")["pm25"].quantile(0.9).rename("nat_p90").shift(1)
    d = d.merge(nat, left_on="date", right_index=True, how="left")
    doy = d["date"].dt.dayofyear
    d["doy_sin"], d["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    d["dow"] = d["date"].dt.dayofweek
    d["year"] = d["date"].dt.year
    return d


FEATURES = ["lag1", "lag2", "lag3", "lag7", "roll3_mean", "roll7_mean", "roll14_mean", "roll30_mean",
            "roll7_std", "roll7_max", "delta1", "state_mean", "state_max", "nat_p90",
            "doy_sin", "doy_cos", "dow", "lat", "lon", "site_clim"]


def scores(y, p) -> dict:
    cat_y, cat_p = np.digitize(y, AQI_BINS[1:-1]), np.digitize(p, AQI_BINS[1:-1])
    ev, pe = y >= USG, p >= USG
    return {"mae": round(mean_absolute_error(y, p), 3), "rmse": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "r2": round(r2_score(y, p), 3), "aqi_category_accuracy": round(float((cat_y == cat_p).mean()), 4),
            "usg_day_recall": round(float((ev & pe).sum() / max(ev.sum(), 1)), 3),
            "usg_day_precision": round(float((ev & pe).sum() / max(pe.sum(), 1)), 3)}


def main() -> None:
    df = pd.read_parquet("data/pm25_site_daily.parquet")
    d = build_features(df)
    # site/month climatology learned from training years only (no look-ahead)
    clim = d[d.year <= 2022].groupby(["site_id", d.date.dt.month])["pm25"].mean().rename("site_clim")
    d = d.join(clim, on=["site_id", d.date.dt.month])
    d = d[d.pm25.notna() & d.lag1.notna()]  # target observed and yesterday observed
    train, val, test = d[d.year <= 2022], d[d.year == 2023], d[d.year == 2024]
    print(f"rows train={len(train):,} val={len(val):,} test={len(test):,} sites={d.site_id.nunique():,}")

    # log1p target: PM2.5 is right-skewed (smoke days are 10x normal); errors become relative.
    model = XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=8, min_child_weight=20,
                         subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror",
                         early_stopping_rounds=100, n_jobs=4, random_state=42, tree_method="hist")
    model.fit(train[FEATURES], np.log1p(train.pm25), eval_set=[(val[FEATURES], np.log1p(val.pm25))], verbose=False)
    pred = np.clip(np.expm1(model.predict(test[FEATURES])), 0, None)
    y = test.pm25.to_numpy()

    results = {
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "best_iteration": int(model.best_iteration),
        "test_2024": {
            "persistence (tomorrow = today)": scores(y, test.lag1.to_numpy()),
            "7-day mean": scores(y, test.roll7_mean.fillna(test.lag1).to_numpy()),
            "site-month climatology": scores(y, test.site_clim.fillna(test.lag1).to_numpy()),
            "XGBoost": scores(y, pred),
        },
    }
    # Dedicated alert model: will tomorrow be Unhealthy for Sensitive Groups (>= 35.5)?
    clf = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=6, min_child_weight=10,
                        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20, eval_metric="aucpr",
                        early_stopping_rounds=100, n_jobs=4, random_state=42, tree_method="hist")
    clf.fit(train[FEATURES], train.pm25 >= USG, eval_set=[(val[FEATURES], val.pm25 >= USG)], verbose=False)
    pv, pt = clf.predict_proba(val[FEATURES])[:, 1], clf.predict_proba(test[FEATURES])[:, 1]
    ev_val, ev = (val.pm25 >= USG).to_numpy(), y >= USG
    # threshold chosen on 2023 so that alerts are right at least 40% of the time (persistence-level precision)
    cands = np.linspace(0.05, 0.95, 91)
    prec = [(ev_val & (pv >= c)).sum() / max((pv >= c).sum(), 1) for c in cands]
    thr = float(next((c for c, pr in zip(cands, prec) if pr >= 0.40), 0.5))
    alert = pt >= thr
    results["alert_model_test_2024"] = {
        "threshold": round(thr, 2), "usg_days_in_test": int(ev.sum()),
        "recall": round(float((alert & ev).sum() / ev.sum()), 3),
        "precision": round(float((alert & ev).sum() / max(alert.sum(), 1)), 3),
        "pr_auc": round(float(average_precision_score(ev, pt)), 3),
        "persistence_recall": results["test_2024"]["persistence (tomorrow = today)"]["usg_day_recall"],
        "persistence_precision": results["test_2024"]["persistence (tomorrow = today)"]["usg_day_precision"],
    }
    b, m = results["test_2024"]["persistence (tomorrow = today)"], results["test_2024"]["XGBoost"]
    results["mae_improvement_vs_persistence_pct"] = round(100 * (1 - m["mae"] / b["mae"]), 1)
    print(json.dumps(results, indent=2))
    (REP / "forecast_metrics.json").write_text(json.dumps(results, indent=2))

    # Figures: feature importance, and a 2024 example at the site with the biggest smoke episode
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0).sort_values()
    plt.figure(figsize=(6, 5)); plt.barh(imp.index, imp.values / imp.sum() * 100, color=BLUE)
    plt.xlabel("% of total gain"); plt.title("What the forecaster relies on"); plt.tight_layout()
    plt.savefig(FIG / "forecast_feature_importance.png", bbox_inches="tight"); plt.close()

    t = test.assign(pred=pred)

    def plot_site(sid, lo, hi, title, fname):
        w = t[(t.site_id == sid) & t.date.between(lo, hi)]
        meta = df[df.site_id == sid].iloc[0]
        fig, ax = plt.subplots(figsize=(11, 3.6))
        ax.plot(w.date, w.pm25, color="k", lw=1.3, label="Observed")
        ax.plot(w.date, w.pred, color=BLUE, lw=1.3, label="XGBoost next-day forecast")
        ax.plot(w.date, w.lag1, color=GREY, lw=1, ls="--", label="Persistence baseline")
        ax.axhline(USG, color=RED, lw=0.8, ls=":")
        ax.text(w.date.iloc[0], USG + 1, "Unhealthy for sensitive groups", color=RED, fontsize=8)
        mae_m = np.abs(w.pm25 - w.pred).mean(); mae_p = np.abs(w.pm25 - w.lag1).mean()
        ax.set(title=f"{title}: {meta.site_name.title()}, {meta.state}  (MAE {mae_m:.1f} vs persistence {mae_p:.1f})",
               ylabel="PM2.5 (ug/m3)")
        ax.legend(frameon=False, loc="upper left"); plt.tight_layout()
        plt.savefig(FIG / fname, bbox_inches="tight"); plt.close()

    bak = t[t.cbsa.fillna("").str.startswith("Bakersfield") & (t.date >= "2024-10-01")]
    cnt = bak.groupby("site_id").pm25.agg(["size", "mean"])
    plot_site(cnt[cnt["size"] >= 60]["mean"].idxmax(), pd.Timestamp("2024-10-01"), pd.Timestamp("2024-12-31"),
              "Winter inversion episode (2024, held out)", "forecast_example.png")
    worst = t.loc[t.pm25.idxmax()]
    plot_site(worst.site_id, worst.date - pd.Timedelta(days=20), worst.date + pd.Timedelta(days=20),
              "Failure case, sudden local fire", "forecast_failure_case.png")
    results["failure_case"] = {"site": str(worst.site_id), "date": str(worst.date.date()), "observed": float(worst.pm25)}
    (REP / "forecast_metrics.json").write_text(json.dumps(results, indent=2))

    rows = list(results["test_2024"].items())
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh([r[0] for r in rows][::-1], [r[1]["mae"] for r in rows][::-1],
            color=[BLUE if r[0] == "XGBoost" else GREY for r in rows][::-1])
    ax.set(xlabel="Mean absolute error, ug/m3 (lower is better)", title="Next-day forecast error on 2024 (held out)")
    plt.tight_layout(); plt.savefig(FIG / "forecast_mae.png", bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    main()
