"""Daily job, step 2: fill in measured values for past forecasts and score them.

    python -m aq.score

The EEA feed for Romania runs weeks behind, so a forecast gets its measured value only once EEA
publishes that day. Scores compare our model with the logged CAMS day-ahead forecast on the same days.
Writes the observed column back into forecasts/forecast_log.csv and data/published/history.json.
"""
import json

import pandas as pd

from . import config as C
from . import data as D
from .models import metrics


def run() -> dict:
    if not C.FORECAST_LOG.exists():
        print("no forecasts logged yet")
        return {}
    log = pd.read_csv(C.FORECAST_LOG, dtype={"issue_date": str, "target_date": str})
    for (pollutant, st), idx in log.groupby(["pollutant", "station"]).groups.items():
        y = D.load_station_daily(pollutant, st)
        y.index = y.index.strftime("%Y-%m-%d")
        log.loc[idx, "observed"] = pd.to_numeric(log.loc[idx, "target_date"].map(y), errors="coerce").round(1)
    log.to_csv(C.FORECAST_LOG, index=False)

    summary = {}
    scored = log.dropna(subset=["observed"])
    for (pollutant, st), g in scored.groupby(["pollutant", "station"]):
        limit = C.DAILY_LIMIT.get(pollutant, float("inf"))
        both = g.dropna(subset=["cams_forecast"])
        summary[f"{pollutant} {st}"] = {
            "model": metrics(both["observed"], both["forecast"], limit),
            "cams_day_ahead": metrics(both["observed"], both["cams_forecast"], limit),
        }

    recent = log.sort_values("target_date").groupby(["pollutant", "station"]).tail(90)
    history = {"generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"),
               "n_forecasts": int(len(log)), "n_scored": int(len(scored)), "summary": summary,
               "rows": json.loads(recent.to_json(orient="records"))}
    C.PUBLISHED.mkdir(parents=True, exist_ok=True)
    (C.PUBLISHED / "history.json").write_text(json.dumps(history, indent=1))
    return history


if __name__ == "__main__":
    h = run()
    print(f"{h.get('n_forecasts', 0)} forecasts logged, {h.get('n_scored', 0)} with a measured value")
    for k, v in h.get("summary", {}).items():
        print(k, v)
