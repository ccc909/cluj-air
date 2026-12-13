"""Baselines, the gradient-boosting forecaster, and the metrics used everywhere."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FULL_COLS, LAG_COLS, MOS_COLS

L_COL = LAG_COLS[0]  # newest observation available at issue time


def _gbm():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=20, random_state=0)


class Forecaster:
    """Two gradient-boosting models.

    full: uses recent measurements (lags) + weather + CAMS + calendar.
    mos:  weather + CAMS + calendar only. Used when recent measurements are missing, which is the
          normal case in operation because the EEA feed for Romania runs weeks behind.
    """

    def fit(self, f: pd.DataFrame) -> "Forecaster":
        train = f.dropna(subset=["target"])
        self.mos = _gbm().fit(train[MOS_COLS], train["target"])
        with_lags = train.dropna(subset=[L_COL])
        self.full = _gbm().fit(with_lags[FULL_COLS], with_lags["target"])
        self.n_train = len(train)
        return self

    def predict(self, f: pd.DataFrame) -> pd.DataFrame:
        has_lag = f[L_COL].notna()
        out = pd.DataFrame(index=f.index)
        out["forecast"] = self.mos.predict(f[MOS_COLS])
        if has_lag.any():
            out.loc[has_lag, "forecast"] = self.full.predict(f.loc[has_lag, FULL_COLS])
        out["model"] = np.where(has_lag, "gbm_full", "gbm_mos")
        return out


def baselines(test: pd.DataFrame, train: pd.DataFrame) -> dict[str, pd.Series]:
    clim = train.dropna(subset=["target"]).groupby(train.dropna(subset=["target"]).index.month)["target"].mean()
    return {
        "persistence": test[L_COL],  # newest available daily mean
        "climatology": pd.Series(test.index.month.map(clim).values, index=test.index, dtype=float),
        "cams": test["cams"],
    }


def metrics(y: pd.Series, p: pd.Series, limit: float) -> dict:
    m = y.notna() & p.notna()
    y, p = y[m], p[m]
    over, flagged = y > limit, p > limit
    return {
        "n_days": int(m.sum()),
        "mae": round(float((y - p).abs().mean()), 2) if len(y) else None,
        "rmse": round(float(np.sqrt(((y - p) ** 2).mean())), 2) if len(y) else None,
        "bias": round(float((p - y).mean()), 2) if len(y) else None,
        "days_over_limit": int(over.sum()),
        "caught": int((over & flagged).sum()),
        "false_alarms": int((~over & flagged).sum()),
    }


def mae_gain_interval(y, p_ref, p_new, block_days=7, n_boot=2000, seed=0):
    """MAE(ref) - MAE(new) with a 90% interval from a weekly block bootstrap.

    Consecutive days are strongly correlated, so resampling single days would make the interval too narrow.
    Positive = the new model is better.
    """
    m = y.notna() & p_ref.notna() & p_new.notna()
    d = ((y - p_ref).abs() - (y - p_new).abs())[m].to_numpy()
    if len(d) < 2 * block_days:
        return None
    blocks = [d[i:i + block_days] for i in range(0, len(d), block_days)]
    rng = np.random.default_rng(seed)
    means = [np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]).mean()
             for _ in range(n_boot)]
    return round(float(d.mean()), 2), round(float(np.percentile(means, 5)), 2), round(float(np.percentile(means, 95)), 2)
