"""Offline checks (no network): no look-ahead in the features, metrics are right, the model can learn."""
import numpy as np
import pandas as pd

from aq import config as C
from aq.features import LAG_COLS, MOS_COLS, WEATHER_COLS, build_features
from aq.models import Forecaster, mae_gain_interval, metrics


def _inputs(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D")
    weather = pd.DataFrame(rng.normal(size=(n, len(WEATHER_COLS))), index=idx, columns=WEATHER_COLS)
    cams = pd.Series(rng.uniform(5, 40, n), index=idx)
    return idx, weather, cams


def test_lag_features_only_look_back_far_enough():
    idx, weather, cams = _inputs(200)
    obs = pd.Series(np.arange(200, dtype=float), index=idx)  # value = day number, so lags reveal their source day
    f = build_features(obs, weather, cams, "2023-01-01", str(idx[-1].date()))
    t = 100
    assert f["obs_lag2"].iloc[t] == t - 2
    assert f["obs_lag3"].iloc[t] == t - 3
    assert f["obs_lag7"].iloc[t] == t - 7
    assert f["obs_mean7"].iloc[t] == np.mean(range(t - 8, t - 1))  # days t-8 .. t-2
    for c in LAG_COLS:
        ok = f[c].notna()
        assert (f.loc[ok, c] <= f.loc[ok, "target"] - C.NEWEST_LAG).all(), c


def test_target_day_row_exists_without_observation():
    idx, weather, cams = _inputs(50)
    obs = pd.Series(1.0, index=idx[:40])  # measurements stop early, as with the EEA delay
    f = build_features(obs, weather, cams, "2023-01-01", str(idx[-1].date()))
    assert len(f) == 50 and f["target"].iloc[-1] != f["target"].iloc[-1]  # NaN target
    assert f[MOS_COLS].iloc[-1].notna().all()  # but the MOS model can still predict it


def test_metrics_on_known_answers():
    y = pd.Series([10.0, 20.0, 30.0])
    assert metrics(y, y, 25)["mae"] == 0
    m = metrics(y, y + 2, 25)
    assert (m["mae"], m["bias"], m["days_over_limit"], m["caught"], m["false_alarms"]) == (2, 2, 1, 1, 0)
    m = metrics(y, pd.Series([30.0, 30.0, 10.0]), 25)
    assert (m["caught"], m["false_alarms"]) == (0, 2)


def test_bootstrap_sign():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.normal(20, 5, 200))
    good, bad = y + rng.normal(0, 1, 200), y + rng.normal(0, 4, 200)
    mean, lo, hi = mae_gain_interval(y, bad, good)
    assert mean > 0 and lo > 0  # the better forecast wins, with an interval clear of zero


def test_forecaster_recovers_planted_signal_and_routes_models():
    idx, weather, cams = _inputs(600)
    rng = np.random.default_rng(2)
    obs = 2 * cams + 3 * weather["blh"] + rng.normal(0, 1, len(idx))  # known truth
    f = build_features(obs, weather, cams, "2023-01-01", str(idx[-1].date()))
    train, test = f.iloc[:500], f.iloc[500:].copy()
    fc = Forecaster().fit(train)
    test.iloc[:50, test.columns.get_indexer(LAG_COLS)] = np.nan  # half the days without recent measurements
    p = fc.predict(test)
    assert (p["model"].iloc[:50] == "gbm_mos").all() and (p["model"].iloc[50:] == "gbm_full").all()
    mae = (p["forecast"] - test["target"]).abs().mean()
    naive = (test["target"] - train["target"].mean()).abs().mean()
    assert mae < 0.3 * naive, (mae, naive)


def test_chronos_sees_nothing_after_issue_time():
    """Forecasting day t (issued the morning of t-1): measurements stop at t-2, covariate forecasts cover t-1 and t."""
    from aq.deep import make_inputs

    idx = pd.date_range("2023-01-01", "2023-03-31", freq="D")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)  # value = day number, so positions are checkable
    cov = pd.DataFrame({"t2m": np.arange(len(idx), dtype=float)}, index=idx)
    day = pd.Timestamp("2023-03-10")
    item = make_inputs(y, day, past_covariates=cov, future_covariates=cov + 1000)
    assert item["target"][-1] == y[day - pd.Timedelta(days=2)]
    assert len(item["past_covariates"]["t2m"]) == len(item["target"])
    assert list(item["future_covariates"]["t2m"]) == [y[day - pd.Timedelta(days=1)] + 1000, y[day] + 1000]


def test_chronos_with_three_week_old_measurements():
    """With lag 21: measurements stop at t-21; covariates are actual up to t-2 and forecast for t-1 and t."""
    from aq.deep import make_inputs

    idx = pd.date_range("2023-01-01", "2023-06-30", freq="D")
    y = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    actual = pd.DataFrame({"t2m": np.arange(len(idx), dtype=float)}, index=idx)
    forecast = actual + 1000
    day = pd.Timestamp("2023-05-10")
    item = make_inputs(y, day, past_covariates=actual, future_covariates=forecast, lag=21)
    fut = item["future_covariates"]["t2m"]
    assert item["target"][-1] == y[day - pd.Timedelta(days=21)]
    assert len(fut) == 21
    assert list(fut[:19]) == list(actual.loc[day - pd.Timedelta(days=20):day - pd.Timedelta(days=2), "t2m"])
    assert list(fut[19:]) == [forecast.loc[day - pd.Timedelta(days=1), "t2m"], forecast.loc[day, "t2m"]]
