"""Daily job, step 1: forecast tomorrow's daily mean at every station and log it.

    python -m aq.forecast

Run on the morning of day D (UTC). Retrains on all measured history (a few seconds), then predicts D+1.
Appends one row per pollutant x station to forecasts/forecast_log.csv, including the CAMS day-ahead
value for the same day: that builds the fair CAMS baseline the backtest cannot provide.
Re-running on the same day replaces that day's rows. Writes data/published/latest.json for the dashboard.
"""
import argparse
import json
from datetime import timedelta

import pandas as pd

from . import config as C
from . import data as D
from .features import build_features
from .models import Forecaster, L_COL

LOG_KEY = ["issue_date", "target_date", "pollutant", "station"]


def run(download: bool = True) -> pd.DataFrame:
    today = D.today_utc()
    target = pd.Timestamp(today + timedelta(days=1))
    if download:
        D.download_eea(refresh=True)

    hist = D.weather_daily(C.HISTORY_START, (today - timedelta(days=1)).isoformat())
    fcst = D.weather_forecast_daily(past_days=1, forecast_days=3)
    weather = pd.concat([hist, fcst[fcst.index > hist.index.max()]])  # forecast only for today onwards

    issued = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M")
    rows = []
    for pollutant in C.DAILY_POLLUTANTS:
        cams = D.cams_daily(pollutant, C.HISTORY_START, target.strftime("%Y-%m-%d"))
        for st in C.STATIONS[pollutant]:
            y = D.load_station_daily(pollutant, st)
            if y.notna().sum() < 300:
                continue
            f = build_features(y, weather, cams, C.HISTORY_START, target.strftime("%Y-%m-%d"))
            fc = Forecaster().fit(f.loc[: y.last_valid_index()])
            p = fc.predict(f.loc[[target]]).iloc[0]
            x = f.loc[target]
            rows.append({
                "issued_utc": issued, "issue_date": today.isoformat(),
                "target_date": target.strftime("%Y-%m-%d"), "pollutant": pollutant, "station": st,
                "model": p["model"], "forecast": round(float(p["forecast"]), 1),
                "cams_forecast": None if pd.isna(x["cams"]) else round(float(x["cams"]), 1),
                "persistence": None if pd.isna(x[L_COL]) else round(float(x[L_COL]), 1),
                "last_obs_date": y.last_valid_index().strftime("%Y-%m-%d"),
                "n_train_days": fc.n_train, "observed": None,
            })
    new = pd.DataFrame(rows)

    C.FORECAST_LOG.parent.mkdir(parents=True, exist_ok=True)
    if C.FORECAST_LOG.exists():
        old = pd.read_csv(C.FORECAST_LOG, dtype={"issue_date": str, "target_date": str})
        merged = pd.concat([old, new]).drop_duplicates(LOG_KEY, keep="last")
    else:
        merged = new
    merged.sort_values(LOG_KEY).to_csv(C.FORECAST_LOG, index=False)

    C.PUBLISHED.mkdir(parents=True, exist_ok=True)
    sensors = D.sensor_community_sensors()
    try:
        outlook = D.hourly_outlook(C.DAILY_POLLUTANTS[0])
    except Exception as e:  # the dashboard can live without the outlook; the forecast itself is already logged
        print("outlook not available:", e)
        outlook = None
    latest = {
        "issued_utc": issued, "target_date": target.strftime("%Y-%m-%d"),
        "daily_limit": C.DAILY_LIMIT, "forecasts": new.drop(columns=["observed"]).to_dict("records"),
        "live_low_cost_sensors": D.summarize_sensors(sensors),
        "sensors": sensors,
        "outlook": outlook,
        "weather_tomorrow": {k: round(float(v), 1) for k, v in weather.loc[target].items() if pd.notna(v)},
    }
    (C.PUBLISHED / "latest.json").write_text(json.dumps(latest, indent=1))
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    out = run(download=not ap.parse_args().no_download)
    print(out.to_string(index=False))
