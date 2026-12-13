"""Turn daily series into one row per target day.

Row t answers: "issued on the morning of day t-1, what is the daily mean on day t?"
So observations may only come from day t-2 or earlier (config.NEWEST_LAG). Weather and CAMS values
are for day t itself: in operation they are forecasts, in the backtest they are what actually happened.
"""
import numpy as np
import pandas as pd

from . import config as C

L = C.NEWEST_LAG
LAG_COLS = [f"obs_lag{L}", f"obs_lag{L + 1}", "obs_lag7", "obs_mean7"]
WEATHER_COLS = ["t2m", "wind", "blh", "blh_min", "precip", "rh"]
CALENDAR_COLS = ["doy_sin", "doy_cos", "dow"]
# MOS = "model output statistics": correct CAMS + weather for this place, without needing recent measurements.
MOS_COLS = WEATHER_COLS + ["cams"] + CALENDAR_COLS
FULL_COLS = MOS_COLS + LAG_COLS


def build_features(obs: pd.Series, weather: pd.DataFrame, cams: pd.Series,
                   start: str, end: str) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="D")
    obs = obs.reindex(idx)
    f = pd.DataFrame(index=idx)
    f["target"] = obs
    f[f"obs_lag{L}"] = obs.shift(L)
    f[f"obs_lag{L + 1}"] = obs.shift(L + 1)
    f["obs_lag7"] = obs.shift(7)
    f["obs_mean7"] = obs.shift(L).rolling(7, min_periods=4).mean()
    f = f.join(weather.reindex(idx)[WEATHER_COLS])
    f["cams"] = cams.reindex(idx)
    f["doy_sin"] = np.sin(2 * np.pi * idx.day_of_year / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * idx.day_of_year / 365.25)
    f["dow"] = idx.day_of_week
    f.index.name = "date"
    return f
