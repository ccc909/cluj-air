# Cluj-Napoca air-quality forecast

Every morning this repository forecasts tomorrow's daily mean PM2.5 (fine particulate matter) at the two
official monitoring stations in Cluj-Napoca that measure it. It publishes the forecast on a dashboard, and
scores each forecast against the measured value once that value is published.

- **Dashboard:** https://cluj-air.onrender.com, a Plotly Dash app ([app.py](app.py)) on Render's free plan. It
  sleeps after 15 minutes without visitors, so the first visit can take about a minute.

## Team

| GitHub handle | Name | Main contribution |
|---|---|---|
| TODO | TODO | TODO |

Decisions are logged in [DECISIONS.md](DECISIONS.md).

## The client and the question

**Who is asking.** The environment department of Cluj-Napoca City Hall. Every afternoon they decide whether
to put out a "bad air tomorrow" notice on the city's app and social channels. The notice asks people with asthma,
the elderly and parents of small children to limit outdoor activity, and asks households not to burn wood.
Official alerts stay the job of the environmental protection agency (APM Cluj); this is an early warning.

**The decision.** One yes/no per day: warn if tomorrow's PM2.5 daily mean is forecast above 25 µg/m³ (the EU
daily limit from 2030). The app also shows the forecast number itself, next to the WHO guideline of 15.

**Which errors hurt.** A missed bad-air day means people are exposed without warning, and it is the error
that ends up in the news. A false alarm costs less, but too many of them and people stop reading the notices.
So the client wants to catch most bad days with few false alarms.

**Metrics, from that.**

| Metric | Why the client cares |
|---|---|
| Bad days caught (out of all days over 25) | The main goal: warnings that matter |
| False alarms | Trust in the notice |
| MAE, mean absolute error (µg/m³) | The number on the app should be close on ordinary days too |
| Bias (mean forecast minus measured) | A forecast that runs low hides bad days |

RMSE is reported too: it punishes big misses more, and big misses happen on the bad days.

**The test set.** Days in time order, never shuffled: the model may only learn from the past. Two whole test
years (2025, and 2026 up to the last measured day), each with a full winter, because winter is when bad days
happen. Every input is limited to what was known on the morning of the day before: the measurement from two
days earlier, and the weather as it was forecast then (see *Results*). All models are scored on the same days.

**What could go wrong in production.** See *Risks in production* below.

## How it works

```
EEA station measurements ─┐
CAMS air-quality model   ─┼─> one row per day ─> gradient boosting ─> forecast for tomorrow
Open-Meteo weather       ─┘                                               │
                                                                          ├─> forecasts/forecast_log.csv
                                                                          └─> data/published/ ─> Dash app
           weeks later, when the EEA publishes that day ─> aq.score fills in the measured value
```

**Timing.** The job runs at 05:00 UTC on day D and forecasts the daily mean of day D+1 (UTC day). At that
moment the newest complete day of measurements is D-1, so every model, including the persistence baseline,
may only use measurements from two or more days before the target day. The backtest uses the same rule.

**The EEA delay.** The EEA publishes Romanian hourly data with a delay of a few weeks (on 2026-12-12 the
newest day was 2026-11-22). So in daily operation there are no recent measurements, and the job runs the
model that does not need them (`gbm_mos`, below). The forecast log records which model was used.

## Data

| Source | What we use | Period | Access |
|---|---|---|---|
| [EEA air-quality download service](https://eeadmz1-downloads-webapp.azurewebsites.net/) | Hourly PM2.5 at stations RO0074A and RO0075A (also PM10, NO2, O3) | 2023 to now; verified up to 2025, unverified for 2026 | Free, no account |
| [Open-Meteo air-quality API](https://open-meteo.com/en/docs/air-quality-api) | CAMS European model PM2.5 for the city grid cell: history and 4-day forecast | 2013 to now | Free, no account |
| [Open-Meteo weather APIs](https://open-meteo.com/) | Temperature, wind, rain, humidity, boundary-layer height: ERA5 history, archived day-ahead forecasts (for the honest test, 2025 on) and the live forecast | 2023 to now | Free, no account |
| [Sensor.Community](https://sensor.community/) | Live readings from about 14 low-cost PM sensors within 15 km. Shown on the dashboard, not used by the model | live | Free, no account |

Raw EEA files are downloaded into `data/raw/` and are not committed. Daily means need at least 18 valid hours.

## Models and baselines

| Name | What it does |
|---|---|
| `persistence` | Tomorrow = the newest measured daily mean (from two days before) |
| `climatology` | Average of the same calendar month in the training years |
| `cams` | The CAMS model value for the target day |
| `gbm_mos` | Gradient boosting on CAMS + weather for the target day + calendar. Needs no recent measurements, so it is the model used in daily operation |
| `gbm_full` | `gbm_mos` plus recent measurements (lags of 2, 3 and 7 days, and a 7-day mean) |
| `chronos` | [Chronos-2](https://huggingface.co/amazon/chronos-2), a deep network pretrained on many time series, used zero-shot: it only sees the measured history |
| `chronos_weather` | Chronos-2 that also gets weather and CAMS: their history, and their forecast for the target day |

Gradient boosting is scikit-learn's `HistGradientBoostingRegressor`, retrained every morning on all measured
history (about 1,400 days; it takes a few seconds). Chronos-2 is never trained on our data; it runs only in the
backtest because it needs PyTorch ([requirements-deep.txt](requirements-deep.txt)).

`persistence`, `gbm_full` and both Chronos-2 variants use the measurement from two days before, which the
daily job does not have: the EEA publishes Romanian data weeks late. So the daily job runs `gbm_mos`. *Results*
also shows how Chronos-2 does with three-week-old measurements.

## Results

Backtest run on 2026-12-12 with two folds: train 2023-2024 and test 2025; train 2023-2025 and test 2026 up to
22 November, the last measured day. Every forecast uses only what was known the morning before: the measurement
from two days earlier and the weather as it was forecast then. All models are scored on the same days. Full
report with RMSE, bias and bootstrap intervals: [reports/backtest_PM25.md](reports/backtest_PM25.md).

**Mean absolute error (µg/m³, lower is better).** Best per row in bold.

| Station, test year | persistence | climatology | cams | chronos | chronos_weather | gbm_mos | gbm_full |
|---|---|---|---|---|---|---|---|
| RO0074A, 2025 | 6.36 | 6.52 | 5.13 | 5.67 | **3.70** | 4.43 | 4.44 |
| RO0074A, 2026 | 4.43 | 6.10 | 3.53 | 3.95 | **2.74** | 4.29 | 3.85 |
| RO0075A, 2025 | 6.41 | 6.68 | 4.87 | 5.54 | **3.82** | 4.30 | 4.29 |
| RO0075A, 2026 | 5.52 | 5.70 | 4.00 | 4.78 | **3.28** | 3.82 | 3.58 |

**Bad-air days (daily mean above 25 µg/m³): caught / false alarms.**

| Station, test year | days scored | bad days | cams | chronos_weather | gbm_mos | gbm_full |
|---|---|---|---|---|---|---|
| RO0074A, 2025 | 365 | 60 | 36 / 17 | 47 / 9 | 46 / 14 | 44 / 15 |
| RO0074A, 2026 | 313 | 19 | 14 / 7 | 15 / 5 | 18 / 29 | 16 / 24 |
| RO0075A, 2025 | 361 | 60 | 37 / 16 | 47 / 10 | 46 / 16 | 47 / 12 |
| RO0075A, 2026 | 315 | 35 | 18 / 3 | 23 / 7 | 29 / 12 | 27 / 12 |

**What we read from it.**

- **Does the deep network beat the baselines? Yes, with the weather.** Chronos-2 with weather and CAMS is the
  most accurate model in all four station-years, 0.3 to 1.1 µg/m³ better than our gradient boosting with the
  same inputs (`gbm_full`). The 90% bootstrap interval of that gap excludes zero in three of the four. Chronos-2
  on the measurements alone beats persistence everywhere but loses to CAMS everywhere: the weather is what makes
  it good.
- **Why it wins.** Chronos-2 re-learns the link between weather and PM2.5 from the recent history it is given,
  so it follows a year that is cleaner than the past. 2026 was cleaner at RO0074A (mean 11.7 µg/m³, against 14
  to 16 in earlier years): our model, trained on those years, was on average 2.4 µg/m³ too high there, and
  Chronos-2 only 0.3.
- **But it needs recent measurements,** and the EEA publishes them about three weeks late. So we tested it
  again with three-week-old measurements, as in real life today
  ([reports/lag_check_PM25.md](reports/lag_check_PM25.md)). It loses most of its lead (MAE 3.4 to 4.3), but it
  still beats CAMS in all four station-years (clearly in three) and matches or beats `gbm_mos` in all four
  (clearly in one: by 0.86 at RO0074A in 2026). Against `gbm_mos` it raises fewer false alarms everywhere but
  catches one or two fewer bad days. It is the best model that can run live today; switching the daily job to it
  is the obvious next step (it needs PyTorch in the GitHub Action).
- **Our operational model (`gbm_mos`) against CAMS.** Better in 2025 at both stations (by 0.6 to 0.7, interval
  above zero), worse at RO0074A in 2026 (by 0.8), level at RO0075A in 2026. It catches more bad days than CAMS
  (46 against 36-37 of 60 in 2025), but in the cleaner 2026 it raised more false alarms.
- **The cost of the honest test is small.** With the weather forecast instead of the weather that happened,
  `gbm_mos` moves by -0.12 to +0.25 µg/m³: one-day-ahead temperature forecasts are very good. Mixing-layer
  height is still a same-day forecast; if a real day-ahead forecast of it were off by a typical 30%, the error
  would grow by 0.10 to 0.23 µg/m³ (by 0.21 to 0.44 at 50%).
- **Caution.** Two stations a few km apart move together, so they are not independent evidence; each test
  year has 19 to 60 bad days, so the bad-day counts are noisy.

## The dashboard

[app.py](app.py) is a Plotly Dash app with a light Frutiger Aero look ([assets/aero.css](assets/aero.css)). It reads
only the small JSON files in `data/published/`, so it starts fast and needs no database. From top to bottom:

- **Tomorrow:** the forecast per station, its status against the WHO guideline (15 µg/m³) and the EU 2030 daily
  limit (25 µg/m³), the CAMS value for comparison, and tomorrow's weather.
- **Map:** live readings from the Sensor.Community low-cost sensors (refreshed every 5 minutes in a background
  thread), and the CAMS grid cell that all model inputs come from.
- **The next four days:** one card per day with the CAMS daily mean, our forecast for tomorrow at each station,
  where each value sits against the WHO guideline and the EU limit, and the forecast mixing-layer height. The
  hour-by-hour chart is one click away.
- **How good is it?** (per station): the 2026 backtest against measurements, model comparison over two test
  years (with the three-week-old-measurements result under it), permutation feature importance, a four-year
  calendar of daily PM2.5, and PM2.5 against mixing-layer height.
- **How it works** and the **forecast log**. The EEA publishes about three weeks late, so live forecasts
  get their measurement only from early January. Below the live log, the last 30 measured days from the
  backtest show what the check will look like, labelled as backtest, not published forecasts.

## Known limitations

- Live scoring waits for the EEA, so a forecast gets its measured value weeks later.
- The location and type (traffic, urban background, industrial) of RO0074A and RO0075A are not yet filled in.
  The EEA download API has no coordinates and the EEA metadata service was down on 2026-12-12. Once
  `STATION_INFO` in `aq/config.py` has them, the stations appear on the map.
- Low-cost sensor readings on the dashboard are not corrected for humidity.
- The forecast day is the UTC day, not the local day.
- Single-day forecasts are sensitive to the library version: scikit-learn 1.8 and 1.10 gave forecasts up to
  2 µg/m³ apart for the same day, while the backtest MAE moved by less than 0.15. Versions are pinned in
  `requirements.txt`; averaging several models would make single forecasts steadier.
- Free APIs can change or go down. The job then fails visibly in the Actions tab and publishes nothing new.
- Two backtest inputs are still a little optimistic: mixing-layer height is a same-day forecast (Open-Meteo
  keeps no day-ahead archive of it) and past CAMS values are same-day runs.

## Risks in production

| What could go wrong | What it would do | What we do about it |
|---|---|---|
| The EEA publishes measurements weeks late | The model cannot use recent measurements, and forecasts are scored weeks later | The daily model needs no recent measurements; the scores fill in when data arrives |
| A data source goes down or changes its format | No forecast that morning | The job fails visibly in the Actions tab and the dashboard keeps the last forecast with its date |
| Rare extreme days (wood smoke during a long inversion, Saharan dust) | Tree models cannot forecast above the highest values they were trained on, so peaks come out too low | Bias and caught days are reported on purpose; a CAMS dust forecast could be added |
| The city changes (heating habits, traffic, a new road, a station moved) | The relation the model learned slowly stops being true (drift) | Retrained every morning on all data; the live score shows if it gets worse |
| A station breaks or is recalibrated | Wrong training data | Only values the EEA marks valid are used; a check for sudden jumps would help |
| People read "within the EU limit" as "safe" | Exposure on days between 15 and 25 | The dashboard always shows the WHO guideline next to the EU limit |
| A library update changes the forecast | The same day gets a different number | Versions are pinned in `requirements.txt` |
| An unofficial number contradicts the official agency | Confusion, and a question of responsibility | Clearly labelled as a student project, never as an official alert |

## Data that could improve it

- **Temperature inversions:** the temperature difference between the ground and about 1.5 km up (Open-Meteo
  gives 850 hPa temperature for free). Winter smog in the Someș valley forms under inversions.
- **Corrected low-cost sensors:** about 14 Sensor.Community sensors report every few minutes. Corrected for
  humidity against the official stations, they would give live measurements, so the models that need recent
  measurements (`gbm_full`, Chronos-2) could run every day.
- **The other stations and pollutants:** PM10 at four stations, and NO2, which tracks traffic.
- **Heating:** heating degree days, the start of the heating season, the price of firewood and gas.
- **Traffic and events:** traffic indices, public transport ridership, big events (UNTOLD, Electric Castle).
- **Satellite and smoke:** aerosol optical depth, fire detections (NASA FIRMS) and the CAMS dust forecast.
- **Ensemble weather forecasts,** to give a range instead of one number.

## Open tasks

- Correct the Sensor.Community readings against the official stations. That would give live measurements,
  so `gbm_full` and Chronos-2 + weather could run every day.
- Start logging the real day-ahead mixing-layer and CAMS forecasts every morning (the daily job already logs
  CAMS), so in a few months the backtest can be fully honest.
- Fine-tune Chronos-2 on Cluj data, or give it more covariates (850 hPa temperature for inversions).
- Forecast PM10 too: add `"PM10"` to `DAILY_POLLUTANTS` in `aq/config.py`.
- A probabilistic forecast (for example quantile regression) to give a chance of exceeding the limit.

## Repository layout

```
aq/config.py      stations, coordinates, limits, paths
aq/data.py        downloads: EEA, CAMS and weather via Open-Meteo, Sensor.Community
aq/features.py    one row per target day; which inputs each model may use
aq/models.py      baselines, gradient boosting, metrics, bootstrap interval
aq/deep.py        Chronos-2, and exactly what it may see for each forecast
aq/backtest.py    python -m aq.backtest  -> reports/, data/published/backtest_*.json
aq/lag_check.py   python -m aq.lag_check -> Chronos-2 with three-week-old measurements
aq/forecast.py    python -m aq.forecast  -> forecasts/forecast_log.csv, data/published/latest.json
aq/score.py       python -m aq.score     -> measured values into the log, data/published/history.json
app.py            the Dash dashboard (reads data/published/)
assets/           the dashboard's styling and icon
render.yaml       hosting configuration for Render
tests/            offline tests: no look-ahead (also for Chronos-2), metrics, planted signal, app renders
feasibility/      the first quick check of the data, kept for reference
.github/workflows/daily-forecast.yml   the daily job
```

## Run it locally

Python 3.11 or newer.

```
pip install -r requirements.txt
pip install -r requirements-deep.txt   # only for the backtest's Chronos-2 comparison (about 1.2 GB)
python -m aq.backtest                  # or: python -m aq.backtest --no-deep
python -m aq.lag_check                 # optional, about 20 minutes
python -m aq.forecast
python -m aq.score
python -m pytest
python app.py
```

Then open http://127.0.0.1:8050.

## Automation

`.github/workflows/daily-forecast.yml` runs every day at 05:00 UTC: it runs the tests, forecasts, scores past
forecasts and commits the results. One-time setup:

1. Actions → *Daily forecast* → **Run workflow**, to check the first run.
2. Host the dashboard on Render (free): sign in to [render.com](https://render.com) with GitHub, then
   New → Blueprint → pick this repository. Render reads [render.yaml](render.yaml) and redeploys on every
   push, so each daily commit also refreshes the dashboard. The free service sleeps after 15 minutes
   without visitors and takes about a minute to wake up: open it a minute before presenting.

## Data attribution

Measurements: European Environment Agency. Air-quality model: Copernicus Atmosphere Monitoring Service,
via Open-Meteo. Weather: Open-Meteo (CC BY 4.0). Low-cost sensors: Sensor.Community (ODbL).
