"""Quick feasibility check: next-day daily-mean PM2.5 at the two Cluj-Napoca EEA stations.

Train 2023-2025 (verified E1a), test 2026-01..2026-11 (unverified E2a).
Baselines: persistence, monthly climatology, CAMS (Open-Meteo) for the target day, gradient boosting.
Includes an alignment control: CAMS-vs-obs correlation must peak at lag 0 if timestamps line up.
"""
import sys, os, json, urllib.request
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

root = sys.argv[1]
LAT, LON = 46.7712, 23.6236
START, END = "2023-01-01", "2026-11-22"
THR = 25.0  # EU 2030 daily PM2.5 limit (Directive 2024/2881)


def load_station(st, pc="06001"):
    parts = []
    for ds in ["e1a", "e2a"]:
        f = os.path.join(root, ds, f"SPO-{st}_{pc}_101.parquet")
        if os.path.exists(f):
            d = pd.read_parquet(f)
            parts.append(d[(d["Validity"] > 0) & (d["Value"] > -999)][["Start", "Value"]])
    d = pd.concat(parts)
    d["Start"] = pd.to_datetime(d["Start"])
    d = d.drop_duplicates("Start").set_index("Start")["Value"].sort_index()
    g = d.resample("D")
    daily = g.mean().where(g.count() >= 18)
    return daily


def get_json(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def om_daily(base, hourly_vars, agg):
    url = f"{base}?latitude={LAT}&longitude={LON}&start_date={START}&end_date={END}&hourly={','.join(hourly_vars)}"
    h = get_json(url)["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").resample("D").agg(agg)


cams = om_daily("https://air-quality-api.open-meteo.com/v1/air-quality", ["pm2_5"], {"pm2_5": "mean"}).rename(columns={"pm2_5": "cams"})
wx = om_daily("https://archive-api.open-meteo.com/v1/archive",
              ["temperature_2m", "wind_speed_10m", "boundary_layer_height", "precipitation", "relative_humidity_2m"],
              {"temperature_2m": "mean", "wind_speed_10m": "mean", "boundary_layer_height": "mean",
               "precipitation": "sum", "relative_humidity_2m": "mean"})
wx.columns = ["t2m", "wind", "blh", "precip", "rh"]


def metrics(y, p):
    m = y.notna() & p.notna()
    y, p = y[m], p[m]
    ex_true, ex_pred = y > THR, p > THR
    tp = int((ex_true & ex_pred).sum())
    return dict(n=int(m.sum()), MAE=round(float((y - p).abs().mean()), 2),
                RMSE=round(float(np.sqrt(((y - p) ** 2).mean())), 2),
                exceed_days=int(ex_true.sum()), hits=tp, false_alarms=int((~ex_true & ex_pred).sum()))


for st in ["RO0074A", "RO0075A"]:
    y = load_station(st).rename("pm25")
    df = pd.concat([y, cams, wx], axis=1).loc[START:END]

    # alignment control: correlation of obs with CAMS shifted by k days
    cors = {k: round(df["pm25"].corr(df["cams"].shift(k)), 3) for k in [-2, -1, 0, 1, 2]}

    # forecast for day D+1 issued with obs through day D
    f = pd.DataFrame(index=df.index)
    f["target"] = df["pm25"]
    for L in [1, 2, 3, 7]:
        f[f"lag{L}"] = df["pm25"].shift(L)
    f["roll7"] = df["pm25"].shift(1).rolling(7, min_periods=4).mean()
    for c in ["t2m", "wind", "blh", "precip", "rh", "cams"]:
        f[c] = df[c]  # target-day weather/CAMS (ERA5 & reanalysis: optimistic stand-in for a real forecast)
    f["doy_sin"] = np.sin(2 * np.pi * f.index.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * f.index.dayofyear / 365.25)
    f["dow"] = f.index.dayofweek

    train = f.loc[:"2025-12-31"].dropna(subset=["target"])
    test = f.loc["2026-01-01":].dropna(subset=["target"])
    clim = train.groupby(train.index.month)["target"].mean()

    preds = {
        "persistence (y_D)": test["lag1"],
        "climatology (month)": pd.Series(test.index.month.map(clim).values, index=test.index),
        "CAMS target day*": test["cams"],
    }
    feats_nocams = [c for c in f.columns if c not in ("target", "cams")]
    feats_all = [c for c in f.columns if c != "target"]
    for name, feats in [("GBM lags+weather", feats_nocams), ("GBM lags+weather+CAMS*", feats_all)]:
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        m.fit(train[feats], train["target"])
        preds[name] = pd.Series(m.predict(test[feats]), index=test.index)
    # positive control: model that sees the target must score ~0 -> confirms the eval harness isn't broken
    pc = test["target"] + np.random.default_rng(0).normal(0, 0.01, len(test))
    preds["[control] oracle+noise"] = pc

    print(f"\n=== {st}  train days={len(train)} test days={len(test)} "
          f"test mean={test['target'].mean():.1f}  CAMS-obs corr by shift {cors}")
    for k, p in preds.items():
        print(f"  {k:26s} {metrics(test['target'], p)}")
    winter = test.index.month.isin([1, 2, 11, 12])
    print(f"  -- winter months only (n={int(winter.sum())}):")
    for k in ["persistence (y_D)", "CAMS target day*", "GBM lags+weather", "GBM lags+weather+CAMS*"]:
        print(f"  {k:26s} {metrics(test['target'][winter], preds[k][winter])}")
