"""Chronos-2: a deep network pretrained on many time series (Amazon, 2025), used zero-shot.

Zero-shot means we never train it on Cluj data. For each test day we hand it the measured history and ask for
the next values, the way you would ask a language model to continue a sentence. Optionally we also give it the
weather and CAMS values ("covariates"): their history, and their forecast for the days it has to predict.

Only the backtest uses this file. It needs the packages in requirements-deep.txt (PyTorch and
chronos-forecasting: about 1.2 GB with the model), so the daily job does not install them.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config as C

MODEL_ID = "amazon/chronos-2"
L = C.NEWEST_LAG  # the newest measurement known on the morning before is from two days before the target


def make_inputs(y: pd.Series, day: pd.Timestamp, past_covariates: pd.DataFrame | None = None,
                future_covariates: pd.DataFrame | None = None, lag: int = L) -> dict:
    """What Chronos-2 may see when forecasting `day`, issued on the morning of the day before.

    target            measurements up to day - lag (normally lag 2; the EEA feed today is about 21 days late)
    past_covariates   weather and CAMS over the same dates (what actually happened)
    future_covariates weather and CAMS from there up to `day`: what actually happened for days already over at
                      issue time (up to day - 2), and the forecast for day - 1 and day
    """
    last_known = day - pd.Timedelta(days=lag)
    history = y.loc[C.HISTORY_START:last_known]
    item = {"target": history.to_numpy(dtype="float32")}
    if past_covariates is not None:
        future_days = pd.date_range(last_known + pd.Timedelta(days=1), day, freq="D")
        past = past_covariates.reindex(history.index)
        future = future_covariates.reindex(future_days)
        over = future_days <= day - pd.Timedelta(days=L)  # days that are already over at issue time
        future.loc[over] = past_covariates.reindex(future_days[over]).to_numpy()
        item["past_covariates"] = {c: past[c].to_numpy(dtype="float32") for c in past.columns}
        item["future_covariates"] = {c: future[c].to_numpy(dtype="float32") for c in future.columns}
    return item


@lru_cache(maxsize=1)
def _pipeline():
    from chronos import Chronos2Pipeline  # optional dependency, see requirements-deep.txt

    return Chronos2Pipeline.from_pretrained(MODEL_ID, device_map="cpu")


def forecast(y: pd.Series, days: pd.DatetimeIndex, past_covariates: pd.DataFrame | None = None,
             future_covariates: pd.DataFrame | None = None, lag: int = L, batch_size: int = 64) -> pd.Series:
    """Median Chronos-2 forecast for each day in `days`, each made only from what was known the morning before."""
    inputs = [make_inputs(y, d, past_covariates, future_covariates, lag) for d in days]
    pipe = _pipeline()
    medians = []
    for i in range(0, len(inputs), batch_size):
        quantiles, _ = pipe.predict_quantiles(inputs[i:i + batch_size], prediction_length=lag, quantile_levels=[0.5])
        # one array per input: (target variates, prediction steps, quantiles); keep the last step, the target day
        medians += [float(np.asarray(q)[0, -1, 0]) for q in quantiles]
    return pd.Series(medians, index=days, name="chronos")
