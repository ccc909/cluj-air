"""Download and tidy the three data sources: EEA station measurements, CAMS (via Open-Meteo), weather."""
import time
from datetime import date

import pandas as pd
import requests

from . import config as C

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "cluj-air-forecast (student project)"


def _get(url, *, method="GET", retries=3, timeout=120, **kw):
    for attempt in range(retries):
        try:
            r = SESSION.request(method, url, timeout=timeout, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))


# ---------------------------------------------------------------- EEA station measurements

def _eea_file_urls(dataset: int) -> list[str]:
    """dataset 2 = verified (E1a, up to last year), dataset 1 = up-to-date unverified (E2a, this year)."""
    body = {
        "countries": ["RO"], "cities": [C.EEA_CITY], "pollutants": list(C.EEA_CODE),
        "dataset": dataset, "source": "Api", "dateTimeStart": None, "dateTimeEnd": None,
        "aggregationType": "hour",
    }
    text = _get(f"{C.EEA_API}/ParquetFile/urls", method="POST", json=body).text
    return [line.strip() for line in text.splitlines() if line.strip().startswith("http")]


def download_eea(refresh: bool = True) -> None:
    """Fetch all Cluj-Napoca parquet files into data/raw/eea/{e1a,e2a}/.

    The verified files only change once a year, so they are downloaded only if missing.
    The up-to-date files change every day, so they are downloaded again when refresh=True.
    """
    for dataset, sub in [(2, "e1a"), (1, "e2a")]:
        folder = C.RAW_DIR / "eea" / sub
        folder.mkdir(parents=True, exist_ok=True)
        for url in _eea_file_urls(dataset):
            path = folder / url.rsplit("/", 1)[-1]
            if path.exists() and (sub == "e1a" or not refresh):
                continue
            path.write_bytes(_get(url).content)


def load_station_hourly(pollutant: str, station: str) -> pd.Series:
    """Valid hourly concentrations (ug/m3) for one station, UTC hour-start index. Verified data win on overlap."""
    code = C.EEA_CODE[pollutant]
    parts = []
    for sub in ["e1a", "e2a"]:
        for path in sorted((C.RAW_DIR / "eea" / sub).glob(f"SPO-{station}_{code}_*.parquet")):
            df = pd.read_parquet(path, columns=["Start", "Value", "Validity"])
            parts.append(df[(df["Validity"] >= 1) & (df["Value"] >= 0)])
    if not parts:
        return pd.Series(dtype=float, name=station)
    df = pd.concat(parts)
    df["Start"] = pd.to_datetime(df["Start"])  # EEA timestamps are UTC (UTC+1 local midnight = 23:00)
    s = df.drop_duplicates("Start", keep="first").set_index("Start")["Value"].sort_index()
    return s.rename(station)


def daily_mean(hourly: pd.Series, min_hours: int = C.MIN_HOURS_PER_DAY) -> pd.Series:
    g = hourly.resample("D")
    return g.mean().where(g.count() >= min_hours)


def load_station_daily(pollutant: str, station: str) -> pd.Series:
    return daily_mean(load_station_hourly(pollutant, station))


# ---------------------------------------------------------------- Open-Meteo: CAMS and weather

def _open_meteo_hourly(base: str, variables: list[str], start: str, end: str) -> pd.DataFrame:
    params = {"latitude": C.LAT, "longitude": C.LON, "hourly": ",".join(variables),
              "start_date": start, "end_date": end, "timezone": "GMT"}
    h = _get(base, params=params).json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def cams_daily(pollutant: str, start: str, end: str) -> pd.Series:
    """CAMS daily mean for the city grid cell.

    For past dates Open-Meteo serves analysis / reanalysis values, not the forecast that was available
    the day before. That makes CAMS look better in a backtest than it really is as a day-ahead forecast.
    The daily job therefore also logs the real CAMS forecast every day (see forecast.py).
    """
    var = C.CAMS_VAR[pollutant]
    df = _open_meteo_hourly("https://air-quality-api.open-meteo.com/v1/air-quality", [var], start, end)
    g = df[var].resample("D")
    return g.mean().where(g.count() >= 18).rename("cams")


WEATHER_HOURLY = ["temperature_2m", "wind_speed_10m", "boundary_layer_height",
                  "precipitation", "relative_humidity_2m"]


def _weather_to_daily(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({
        "t2m": df["temperature_2m"].resample("D").mean(),
        "wind": df["wind_speed_10m"].resample("D").mean(),
        "blh": df["boundary_layer_height"].resample("D").mean(),
        "blh_min": df["boundary_layer_height"].resample("D").min(),
        "precip": df["precipitation"].resample("D").sum(min_count=18),
        "rh": df["relative_humidity_2m"].resample("D").mean(),
    })
    return d


def weather_daily(start: str, end: str) -> pd.DataFrame:
    """Observed weather for past days (ERA5 reanalysis; the last few days come from Open-Meteo's best model)."""
    df = _open_meteo_hourly("https://archive-api.open-meteo.com/v1/archive", WEATHER_HOURLY, start, end)
    return _weather_to_daily(df)


def weather_dayahead_daily(start: str, end: str) -> pd.DataFrame:
    """Past weather as it was FORECAST the day before: what the daily job would really have seen.

    Used to test the model honestly. Temperature, wind, rain and humidity come from Open-Meteo's archive of
    older forecast runs ("previous_day1" = forecast made one day earlier, 24-48 hours ahead). Boundary-layer
    height is not kept in that archive, so it comes from the archive of same-day forecasts (0-24 hours ahead),
    which is still a little optimistic. Both archives start too late for 2023, so use this for 2025 onwards.
    """
    others = [v for v in WEATHER_HOURLY if v != "boundary_layer_height"]
    old_runs = _open_meteo_hourly("https://previous-runs-api.open-meteo.com/v1/forecast",
                                  [f"{v}_previous_day1" for v in others], start, end)
    old_runs.columns = [c.removesuffix("_previous_day1") for c in old_runs.columns]
    blh = _open_meteo_hourly("https://historical-forecast-api.open-meteo.com/v1/forecast",
                             ["boundary_layer_height"], start, end)
    return _weather_to_daily(old_runs.join(blh))


def weather_forecast_daily(past_days: int = 3, forecast_days: int = 3) -> pd.DataFrame:
    """Weather forecast for the next days, as available right now."""
    params = {"latitude": C.LAT, "longitude": C.LON, "hourly": ",".join(WEATHER_HOURLY),
              "past_days": past_days, "forecast_days": forecast_days, "timezone": "GMT"}
    h = _get("https://api.open-meteo.com/v1/forecast", params=params).json()["hourly"]
    df = pd.DataFrame(h)
    df["time"] = pd.to_datetime(df["time"])
    return _weather_to_daily(df.set_index("time"))


# ---------------------------------------------------------------- Sensor.Community (live, low-cost)

def sensor_community_sensors(radius_km: int = 15) -> list[dict]:
    """Latest reading of every low-cost PM sensor near the centre (last 5 minutes). Uncorrected.

    Low-cost optical sensors read high in humid air, so these are shown for context only and are not
    used by the model. Correcting them against the official stations is an open task (see README).
    """
    url = f"https://data.sensor.community/airrohr/v1/filter/area={C.LAT},{C.LON},{radius_km}"
    try:
        rows = _get(url, retries=2, timeout=30).json()  # it can take 15 s to answer
    except requests.RequestException:
        return []
    latest = {}
    for r in rows:
        vals = {v["value_type"]: v["value"] for v in r["sensordatavalues"]}
        if "P2" not in vals:
            continue
        try:
            rec = {"id": r["sensor"]["id"], "type": r["sensor"]["sensor_type"]["name"],
                   "lat": round(float(r["location"]["latitude"]), 4), "lon": round(float(r["location"]["longitude"]), 4),
                   "pm25": round(float(vals["P2"]), 1),
                   "pm10": round(float(vals["P1"]), 1) if "P1" in vals else None,
                   "timestamp_utc": r["timestamp"]}
        except (ValueError, KeyError, TypeError):
            continue
        if rec["id"] not in latest or rec["timestamp_utc"] > latest[rec["id"]]["timestamp_utc"]:
            latest[rec["id"]] = rec
    return sorted(latest.values(), key=lambda s: s["id"])


def summarize_sensors(sensors: list[dict]) -> dict:
    if not sensors:
        return {}
    pm25 = pd.Series([s["pm25"] for s in sensors])
    pm10 = pd.Series([s["pm10"] for s in sensors if s["pm10"] is not None])
    return {"pm25_median": round(float(pm25.median()), 1),
            "pm10_median": round(float(pm10.median()), 1) if len(pm10) else None,
            "n_sensors": len(sensors), "timestamp_utc": max(s["timestamp_utc"] for s in sensors)}


def sensor_community_now(radius_km: int = 15) -> dict:
    return summarize_sensors(sensor_community_sensors(radius_km))


# ---------------------------------------------------------------- hourly outlook for the dashboard

def hourly_outlook(pollutant: str, days: int = 4) -> dict:
    """CAMS hourly forecast and forecast mixing-layer height (boundary-layer height) from today on."""
    aq = _get("https://air-quality-api.open-meteo.com/v1/air-quality",
              params={"latitude": C.LAT, "longitude": C.LON, "hourly": C.CAMS_VAR[pollutant],
                      "forecast_days": days, "timezone": "GMT"}).json()["hourly"]
    wx = _get("https://api.open-meteo.com/v1/forecast",
              params={"latitude": C.LAT, "longitude": C.LON, "hourly": "boundary_layer_height,temperature_2m",
                      "forecast_days": days, "timezone": "GMT"}).json()["hourly"]
    return {"time": aq["time"], "cams": aq[C.CAMS_VAR[pollutant]],
            "blh_time": wx["time"], "blh": wx["boundary_layer_height"], "t2m": wx["temperature_2m"]}


def today_utc() -> date:
    return pd.Timestamp.now(tz="UTC").date()
