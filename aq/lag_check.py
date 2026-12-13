"""Could Chronos-2 + weather run live? A what-if test with three-week-old measurements.

In the backtest, Chronos-2 + weather is the best model, but it gets the measurement from two days before.
In real life the EEA feed for Romania is about three weeks behind (on 2026-12-12 the newest day was
2026-11-22). This script repeats the test with measurements that are 21 days old, and compares with the
models that need no recent measurements: gbm_mos (the one the daily job runs) and CAMS.

    python -m aq.lag_check      # needs requirements-deep.txt; takes about 20 minutes on a laptop

Writes reports/lag_check_PM25.md and data/published/lag_check_PM25.json (the dashboard shows it if present).
"""
import json

import pandas as pd

from . import config as C
from . import data as D
from . import deep
from .features import WEATHER_COLS, build_features
from .models import Forecaster, mae_gain_interval, metrics

LAG = 21
POLLUTANT = "PM2.5"


def run() -> dict:
    limit = C.DAILY_LIMIT[POLLUTANT]
    obs = {st: D.load_station_daily(POLLUTANT, st) for st in C.STATIONS[POLLUTANT]}
    end = max(s.last_valid_index() for s in obs.values()).strftime("%Y-%m-%d")
    weather = D.weather_daily(C.HISTORY_START, end)
    weather_fc = D.weather_dayahead_daily("2025-01-01", end)
    cams = D.cams_daily(POLLUTANT, C.HISTORY_START, end)
    folds = [("test 2025", "2024-12-31", "2025-01-01", "2025-12-31"),
             (f"test 2026 (to {end})", "2025-12-31", "2026-01-01", end)]
    cols = WEATHER_COLS + ["cams"]
    out = {"lag_days": LAG, "last_observation": end, "stations": {}}
    for st, y in obs.items():
        f = build_features(y, weather, cams, C.HISTORY_START, end)
        f_fc = build_features(y, weather_fc, cams, C.HISTORY_START, end)
        out["stations"][st] = {}
        for name, train_end, t0, t1 in folds:
            print(f"{st}, {name}", flush=True)
            train, test = f.loc[:train_end], f_fc.loc[t0:t1]
            fc = Forecaster().fit(train)
            preds = {
                "cams": test["cams"],
                "gbm_mos": pd.Series(fc.mos.predict(test[fc.mos.feature_names_in_]), index=test.index),
                "chronos_weather_lag21": deep.forecast(y, test.index, past_covariates=f[cols],
                                                       future_covariates=f_fc[cols], lag=LAG),
            }
            common = test["target"].notna()
            for p in preds.values():
                common &= p.notna()
            yt = test["target"][common]
            res = {k: metrics(yt, p[common], limit) for k, p in preds.items()}
            res["_gain_vs_gbm_mos"] = mae_gain_interval(yt, preds["gbm_mos"][common], preds["chronos_weather_lag21"][common])
            res["_gain_vs_cams"] = mae_gain_interval(yt, preds["cams"][common], preds["chronos_weather_lag21"][common])
            out["stations"][st][name] = res

    lines = ["# What if the newest measurement is three weeks old?", "",
             f"Chronos-2 + weather given measurements up to {LAG} days before the target day, against the models that "
             "need no recent measurements. Mean absolute error in ug/m3; bad days caught / false alarms.", "",
             "| Station, test | days | cams | gbm_mos | chronos_weather_lag21 | gain vs gbm_mos (90% interval) |",
             "|---|---|---|---|---|---|"]
    for st, folds_res in out["stations"].items():
        for name, r in folds_res.items():
            g = r["_gain_vs_gbm_mos"]
            cell = lambda k: f"{r[k]['mae']} ({r[k]['caught']}/{r[k]['false_alarms']})"
            lines.append(f"| {st}, {name} | {r['cams']['n_days']} | {cell('cams')} | {cell('gbm_mos')} | "
                         f"{cell('chronos_weather_lag21')} | {g[0]} ({g[1]} to {g[2]}) |")
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "lag_check_PM25.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.PUBLISHED / "lag_check_PM25.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    run()
    print((C.REPORTS_DIR / "lag_check_PM25.md").read_text(encoding="utf-8"))
