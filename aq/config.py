"""Project-wide settings. Change things here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Cluj-Napoca city centre. Open-Meteo snaps this to its grid (CAMS ~0.1 deg, weather ~0.1-0.25 deg),
# so all stations share the same model/weather inputs.
LAT, LON = 46.7712, 23.6236

# EEA station codes inside Cluj-Napoca and what they measure (checked 2026-12-12).
# PM2.5 has full hourly coverage at RO0074A and RO0075A from 2023 on.
STATIONS = {
    "PM2.5": ["RO0074A", "RO0075A"],
    "PM10": ["RO0074A", "RO0075A", "RO0073A", "RO0076A"],
}

# EEA pollutant codes (used in the parquet file names) and the matching Open-Meteo CAMS variable.
EEA_CODE = {"PM2.5": "06001", "PM10": "00005", "NO2": "00008", "O3": "00007"}
CAMS_VAR = {"PM2.5": "pm2_5", "PM10": "pm10", "NO2": "nitrogen_dioxide", "O3": "ozone"}

# Daily limits that apply in the EU from 2030 (Directive (EU) 2024/2881), in ug/m3.
DAILY_LIMIT = {"PM2.5": 25.0, "PM10": 45.0}

# Pollutants the daily job forecasts. Add "PM10" here to forecast it too.
DAILY_POLLUTANTS = ["PM2.5"]

HISTORY_START = "2023-01-01"
MIN_HOURS_PER_DAY = 18  # a daily mean needs at least this many valid hours

# The job runs on the morning of day D (UTC) and forecasts the daily mean of D+1 (UTC day).
# At that moment the last complete day of observations is D-1, so the newest usable lag is 2 days.
NEWEST_LAG = 2

EEA_API = "https://eeadmz1-downloads-api-appservice.azurewebsites.net"
EEA_CITY = "Cluj-Napoca"

RAW_DIR = ROOT / "data" / "raw"
REPORTS_DIR = ROOT / "reports"
FORECAST_LOG = ROOT / "forecasts" / "forecast_log.csv"
PUBLISHED = ROOT / "data" / "published"  # small JSON files the dashboard reads; committed by the daily job

# Station locations for the map. The EEA download API does not return coordinates, and the EEA metadata
# service was down when this was written (2026-12-12), so they are not filled in yet. Markers for the
# official stations appear on the map as soon as a station has lat/lon here.
STATION_INFO = {
    "RO0074A": {"lat": None, "lon": None, "type": None},
    "RO0075A": {"lat": None, "lon": None, "type": None},
}

# The CAMS / Open-Meteo grid cell that all model inputs come from (centre returned by the API, 0.1 deg cells).
CAMS_CELL = {"lat": 46.8, "lon": 23.6, "size_deg": 0.1}
