"""Backtest: how well would each model have forecast next-day daily means in past years?

    python -m aq.backtest                  # PM2.5, downloads fresh data
    python -m aq.backtest --no-download    # reuse files in data/raw
    python -m aq.backtest --no-deep        # skip Chronos-2 (needs requirements-deep.txt)

Two folds, so the result does not hang on a single year:
    train 2023-2024 -> test 2025      train 2023-2025 -> test 2026 (up to the last measured day)

Honest test: the models are trained on the weather that actually happened, but tested with the weather
FORECAST the day before, exactly like the daily job. The score with actual weather is kept as an upper bound.
Every model is scored on the same days (days where all of them have a value).
Writes reports/backtest_<pollutant>.md / .json and data/published/backtest_<pollutant>.json for the dashboard,
including the full daily history and permutation feature importances for the test year 2026.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from . import data as D
from .features import FULL_COLS, MOS_COLS, WEATHER_COLS, build_features
from .models import Forecaster, L_COL, baselines, mae_gain_interval, metrics

MODELS = ["persistence", "climatology", "cams", "chronos", "chronos_weather", "gbm_mos", "gbm_full"]

CAVEATS = """\
How to read this:
- Test inputs are what was known the morning before: temperature, wind, rain and humidity are the forecasts
  made one day earlier. Two inputs are still a little optimistic: mixing-layer height is a same-day forecast
  (no day-ahead archive exists; see the sensitivity check), and past CAMS values are same-day CAMS runs.
- `persistence`, `chronos`, `chronos_weather` and `gbm_full` need the measurement from two days before.
  In operation the EEA feed for Romania runs weeks behind, so only `gbm_mos`, `cams` and `climatology`
  can run live; `gbm_mos` is the model the daily job uses.
- Chronos-2 is used zero-shot: it was never trained on our data. It was released in October 2025, so it
  cannot have seen the 2026 test year.
- The stations are a few km apart and move together: they are not independent evidence.
"""


def run(pollutant: str, download: bool, deep: bool = True) -> dict:
    if download:
        D.download_eea(refresh=True)
    limit = C.DAILY_LIMIT.get(pollutant, float("inf"))
    obs = {st: D.load_station_daily(pollutant, st) for st in C.STATIONS[pollutant]}
    end = max(s.last_valid_index() for s in obs.values() if s.notna().any()).strftime("%Y-%m-%d")
    weather = D.weather_daily(C.HISTORY_START, end)                 # what actually happened
    weather_fc = D.weather_dayahead_daily("2025-01-01", end)        # what was forecast the day before
    cams = D.cams_daily(pollutant, C.HISTORY_START, end)
    if deep:
        from . import deep as chronos  # imported here: torch is only needed for this part

    folds = [("test 2025", "2024-12-31", "2025-01-01", "2025-12-31"),
             (f"test 2026 (to {end})", "2025-12-31", "2026-01-01", end)]
    report = {"pollutant": pollutant, "daily_limit": limit, "last_observation": end,
              "generated_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"), "stations": {}}
    series_out, importance = {}, {}

    for st, y in obs.items():
        f = build_features(y, weather, cams, C.HISTORY_START, end)       # actual weather: for training
        f_fc = build_features(y, weather_fc, cams, C.HISTORY_START, end)  # forecast weather: for testing
        report["stations"][st] = {}
        for name, train_end, t0, t1 in folds:
            train, test, test_actual = f.loc[:train_end], f_fc.loc[t0:t1], f.loc[t0:t1]
            if train["target"].notna().sum() < 300 or test["target"].notna().sum() < 30:
                continue  # not enough data at this station for this fold
            print(f"{st}, {name}: {len(test)} days{' (Chronos-2 takes a few minutes)' if deep else ''}", flush=True)
            fc = Forecaster().fit(train)
            preds = baselines(test, train)
            if deep:
                preds["chronos"] = chronos.forecast(y, test.index)
                preds["chronos_weather"] = chronos.forecast(
                    y, test.index, past_covariates=f[WEATHER_COLS + ["cams"]], future_covariates=f_fc[WEATHER_COLS + ["cams"]])
            preds["gbm_mos"] = _predict(fc.mos, test)
            preds["gbm_full"] = _predict(fc.full, test).where(test[L_COL].notna())
            preds = {k: preds[k] for k in MODELS if k in preds}

            common = test["target"].notna()
            for p in preds.values():
                common &= p.notna()
            yt = test["target"][common]
            res = {k: metrics(yt, p[common], limit) for k, p in preds.items()}
            gains = [("full_vs_persistence", "persistence", "gbm_full"), ("mos_vs_cams", "cams", "gbm_mos"),
                     ("chronos_vs_persistence", "persistence", "chronos"),
                     ("full_vs_chronos_weather", "chronos_weather", "gbm_full")]
            for key, ref, new in gains:
                if ref in preds and new in preds:
                    res[f"_gain_{key}"] = mae_gain_interval(yt, preds[ref][common], preds[new][common])
            # Upper bound: the same trained models, fed the weather that actually happened.
            res["_actual_weather"] = {
                "gbm_mos": metrics(yt, _predict(fc.mos, test_actual)[common], limit),
                "gbm_full": metrics(yt, _predict(fc.full, test_actual)[common], limit)}
            res["_blh_sensitivity"] = _blh_sensitivity(fc.mos, test[common], yt)
            res["_test_mean"] = round(float(yt.mean()), 1)
            report["stations"][st][name] = res

            if t0.startswith("2026"):
                s = pd.DataFrame({"observed": test["target"], **preds}).round(1)
                series_out[st] = {"dates": s.index.strftime("%Y-%m-%d").tolist(),
                                  **{c: [None if pd.isna(v) else float(v) for v in s[c]] for c in s.columns}}
                importance[st] = {
                    "gbm_mos": _importance(fc.mos, test.dropna(subset=["target"]), MOS_COLS),
                    "gbm_full": _importance(fc.full, test.dropna(subset=["target", L_COL]), FULL_COLS),
                }

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    C.PUBLISHED.mkdir(parents=True, exist_ok=True)
    tag = pollutant.replace(".", "")
    (C.REPORTS_DIR / f"backtest_{tag}.json").write_text(json.dumps(report, indent=1))
    (C.REPORTS_DIR / f"backtest_{tag}.md").write_text(to_markdown(report), encoding="utf-8")
    daily = pd.DataFrame({st: y for st, y in obs.items()}).reindex(pd.date_range(C.HISTORY_START, end, freq="D"))
    history = {"dates": daily.index.strftime("%Y-%m-%d").tolist(),
               "observed": {st: _clean(daily[st]) for st in daily.columns},
               "cams": _clean(cams.reindex(daily.index)),
               **{c: _clean(weather[c].reindex(daily.index)) for c in ["blh", "t2m", "wind", "precip"]}}
    (C.PUBLISHED / f"backtest_{tag}.json").write_text(json.dumps(
        {"summary": report, "series": series_out, "importance": importance, "daily": history}))
    return report


def _predict(model, rows: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(rows[model.feature_names_in_]), index=rows.index)


def _blh_sensitivity(model, rows: pd.DataFrame, y: pd.Series, repeats: int = 20) -> dict:
    """MAE of gbm_mos if the mixing-layer forecast were off by a typical 0/15/30/50 % (random, same factor
    for the daily mean and the night minimum). No day-ahead archive of mixing-layer height exists, so this
    shows how much the honest score could still drop."""
    rng = np.random.default_rng(0)
    out = {}
    for err in [0.0, 0.15, 0.30, 0.50]:
        maes = []
        for _ in range(repeats if err else 1):
            noisy = rows.copy()
            factor = np.exp(rng.normal(0, err, len(rows)))
            noisy["blh"] *= factor
            noisy["blh_min"] *= factor
            maes.append(float((_predict(model, noisy) - y).abs().mean()))
        out[f"{err:.0%}"] = round(float(np.mean(maes)), 2)
    return out


def _clean(s: pd.Series) -> list:
    return [None if pd.isna(v) else round(float(v), 1) for v in s]


def _importance(model, rows: pd.DataFrame, cols: list[str]) -> dict:
    """How much the test MAE grows (ug/m3) when one input is shuffled. Bigger = the model leans on it more."""
    r = permutation_importance(model, rows[cols], rows["target"], n_repeats=10, random_state=0,
                               scoring="neg_mean_absolute_error")
    return {c: [round(float(m), 3), round(float(s), 3)] for c, m, s in zip(cols, r.importances_mean, r.importances_std)}


def to_markdown(r: dict) -> str:
    lines = [f"# Backtest: next-day daily mean {r['pollutant']}, Cluj-Napoca", "",
             f"Generated {r['generated_utc']} UTC. Last measured day: {r['last_observation']}. "
             f"'Over limit' = daily mean above {r['daily_limit']} ug/m3.", "", CAVEATS]
    gain_labels = {"_gain_full_vs_persistence": "gbm_full vs persistence", "_gain_mos_vs_cams": "gbm_mos vs CAMS",
                   "_gain_chronos_vs_persistence": "chronos vs persistence",
                   "_gain_full_vs_chronos_weather": "gbm_full vs chronos_weather"}
    for st, folds in r["stations"].items():
        for fold, res in folds.items():
            n = res["persistence"]["n_days"]
            lines += [f"## {st}, {fold}", "",
                      f"{n} days scored, mean {res['_test_mean']} ug/m3, "
                      f"{res['persistence']['days_over_limit']} days over the limit.", "",
                      "| model | MAE | RMSE | bias | over-limit days caught | false alarms |",
                      "|---|---|---|---|---|---|"]
            for k, m in res.items():
                if not k.startswith("_"):
                    lines.append(f"| {k} | {m['mae']} | {m['rmse']} | {m['bias']} | "
                                 f"{m['caught']} / {m['days_over_limit']} | {m['false_alarms']} |")
            for k, m in res["_actual_weather"].items():
                lines.append(f"| {k}, actual weather (upper bound) | {m['mae']} | {m['rmse']} | {m['bias']} | "
                             f"{m['caught']} / {m['days_over_limit']} | {m['false_alarms']} |")
            lines.append("")
            for key, label in gain_labels.items():
                g = res.get(key)
                if g:
                    lines.append(f"- MAE gain, {label}: {g[0]} ug/m3 (90% block-bootstrap interval {g[1]} to {g[2]}).")
            s = res["_blh_sensitivity"]
            lines.append("- gbm_mos MAE if the mixing-layer forecast were off by a typical "
                         + ", ".join(f"{k}: {v}" for k, v in s.items()) + ".")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pollutant", default="PM2.5", choices=list(C.STATIONS))
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--no-deep", action="store_true", help="skip Chronos-2")
    a = ap.parse_args()
    rep = run(a.pollutant, download=not a.no_download, deep=not a.no_deep)
    print(to_markdown(rep))
