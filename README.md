# Cluj-Napoca air-quality forecast

Every morning this repository forecasts tomorrow's daily mean PM2.5 (fine particulate matter) at the two
official monitoring stations in Cluj-Napoca that measure it, publishes the forecast on a dashboard, and scores
each forecast once the measured value is published.

**Live dashboard: https://cluj-air.onrender.com** (free hosting: after 15 minutes without visitors it sleeps, so
the first visit can take about a minute).

![The dashboard: tomorrow's forecast per station and live low-cost sensors on the map](docs/img/dashboard-top.png)

## Team

| Member | Main contributions |
|---|---|
| Mihai Moldovan | Data ingestion and feature engineering (`aq/data.py`, `aq/features.py`, `feasibility/`), baselines and gradient-boosting models (`aq/models.py`), daily forecast/scoring automation (`aq/forecast.py`, `aq/score.py`, `.github/workflows/daily-forecast.yml`), and Render deployment |
| Marc Grec | Chronos-2 integration (`aq/deep.py`), chronological backtesting, block-bootstrap evaluation and three-week lag analysis (`aq/backtest.py`, `aq/lag_check.py`, `reports/`), automated leakage and dashboard tests (`tests/`), and the Plotly Dash dashboard (`app.py`, `assets/`) |

Problem formulation, metric selection, and documentation (`README.md`, `DECISIONS.md`) were done jointly.

## The problem

On cold, still winter days, fine particles build up near the ground in Cluj-Napoca: in 2025 the two stations
measured 60 and 61 days above the EU daily limit of 25 µg/m³.

**The client** is the environment department of Cluj-Napoca City Hall. Every afternoon it decides whether to
put out a "bad air tomorrow" notice, asking people with asthma, the elderly and parents of small children to limit
time outdoors, and households not to burn wood. Official alerts stay the job of the environmental protection
agency (APM Cluj); this is an early warning.

**The decision** is one yes/no per day: warn if tomorrow's daily mean is forecast above 25 µg/m³. A missed bad
day leaves people exposed without warning; a false alarm costs less, but too many and people stop reading the
notices. That gives the metrics:

| Metric | Why the client cares |
|---|---|
| Bad days caught (out of all days above 25) | The main goal: warnings that matter |
| False alarms | Trust in the notice |
| MAE, mean absolute error (µg/m³) | The number shown should be close on ordinary days too |
| Bias (mean forecast minus measured) | A forecast that runs low hides bad days |

## How it works

```mermaid
flowchart LR
    subgraph src["Free data sources"]
        EEA["EEA stations<br/>hourly PM2.5"]
        CAMS["CAMS air-quality<br/>forecast"]
        WX["Weather forecast<br/>incl. mixing layer"]
    end
    subgraph job["GitHub Action, every morning"]
        FE["One row per day<br/>aq/features.py"]
        GB["Gradient boosting<br/>retrained daily"]
        SC["Score past forecasts<br/>aq/score.py"]
    end
    EEA --> FE
    CAMS --> FE
    WX --> FE
    FE --> GB
    GB --> FILES[("forecast_log.csv<br/>data/published/")]
    EEA -. "about 3 weeks later" .-> SC
    SC --> FILES
    FILES --> APP["Dash dashboard<br/>on Render"]
```

The job runs at 05:00 UTC, commits its results to this repository, and Render redeploys the dashboard from
them, so there is no database. Every model may only use what is known at that moment:

```mermaid
flowchart LR
    A["Day D−1<br/>newest measurement<br/>a model may use"] --> B["Day D, 05:00 UTC<br/>forecast made<br/>and published"]
    B --> C["Day D+1<br/>the day forecast<br/>(daily mean)"]
    C --> D["About 3 weeks later<br/>EEA publishes D+1,<br/>forecast is scored"]
```

In practice the EEA publishes Romanian measurements about three weeks late (on 12 December the newest day was
22 November), so the daily job runs the model that needs no recent measurements (`gbm_mos`, below).

## Data

| Source | What we use | Period |
|---|---|---|
| [EEA air-quality download service](https://eeadmz1-downloads-webapp.azurewebsites.net/) | Hourly PM2.5 at stations RO0074A and RO0075A, the target | 2023 to now (2026 not yet verified by the EEA) |
| [Open-Meteo air-quality API](https://open-meteo.com/en/docs/air-quality-api) | CAMS, the European air-quality model: PM2.5 for the city's grid cell, history and 4-day forecast | 2023 to now |
| [Open-Meteo weather APIs](https://open-meteo.com/) | Temperature, wind, rain, humidity and mixing-layer height: history, archived day-ahead forecasts (for the test) and the live forecast | 2023 to now |
| [Sensor.Community](https://sensor.community/) | About 14 low-cost sensors within 15 km, shown on the map only | live |

All four are free and need no account. A day counts only if at least 75% of its hours (18) were measured. The
raw EEA files go to `data/raw/` and are not committed. The model also gets the time of year and the day of the
week.

![Four years of daily PM2.5, and PM2.5 against mixing-layer height](docs/img/data.png)

Bad days come in winter (left). The **mixing layer** is the layer of air near the ground that pollution mixes
into: when it is low, as on cold, still nights, pollution is trapped and PM2.5 rises (right, rank correlation
−0.65 at RO0074A). That is why the model gets the mixing-layer height forecast.

## Models

| Name | What it does |
|---|---|
| `persistence` | Tomorrow = the newest measured daily mean |
| `climatology` | The average of the same month in the training years |
| `cams` | The CAMS forecast for the day: the professional forecast to beat |
| `gbm_mos` | Gradient boosting on CAMS, weather and calendar. Needs no recent measurements: **the model that runs every day** |
| `gbm_full` | `gbm_mos` plus recent measurements (2, 3 and 7 days back, 7-day mean) |
| `chronos` | [Chronos-2](https://huggingface.co/amazon/chronos-2), a deep network pretrained on many time series, used zero-shot on the measured history |
| `chronos_weather` | Chronos-2 that also gets the weather and CAMS |

Gradient boosting is scikit-learn's `HistGradientBoostingRegressor`, retrained every morning on all history
(about 1,400 days, a few seconds) and kept small so it does not memorise noise. Chronos-2 is never trained on our
data; it runs only in the backtest, because it needs PyTorch.

## Testing it fairly

```mermaid
gantt
    title Two test years, each model trained only on the years before
    dateFormat YYYY-MM-DD
    axisFormat %Y
    tickInterval 12month
    todayMarker off
    section Fold 1
    Train 2023 to 2024 :done, 2023-01-01, 2024-12-31
    Test 2025 :active, 2025-01-01, 2025-12-31
    section Fold 2
    Train 2023 to 2025 :done, 2023-01-01, 2025-12-31
    Test 2026 to 22 Nov :active, 2026-01-01, 2026-11-22
```

- **Time order, never shuffled,** and every test year has a full winter, when bad days happen.
- **Only what was known the morning before:** the measurement from two days earlier, and the weather as it was
  *forecast* the day before, not as it happened. Automated tests fail if any model sees later data.
- **All models are scored on the same days.** Uncertainty comes from resampling whole weeks, because
  neighbouring days are alike.

## Results

**Mean absolute error (µg/m³, lower is better), best per row in bold.**

| Station, test year | persistence | climatology | cams | chronos | chronos_weather | gbm_mos | gbm_full |
|---|---|---|---|---|---|---|---|
| RO0074A, 2025 | 6.36 | 6.52 | 5.13 | 5.67 | **3.70** | 4.43 | 4.44 |
| RO0074A, 2026 | 4.43 | 6.10 | 3.53 | 3.95 | **2.74** | 4.29 | 3.85 |
| RO0075A, 2025 | 6.41 | 6.68 | 4.87 | 5.54 | **3.82** | 4.30 | 4.29 |
| RO0075A, 2026 | 5.52 | 5.70 | 4.00 | 4.78 | **3.28** | 3.82 | 3.58 |

**Bad days (above 25 µg/m³): caught / false alarms.**

| Station, test year | bad days | cams | chronos_weather | gbm_mos | gbm_full |
|---|---|---|---|---|---|
| RO0074A, 2025 | 60 | 36 / 17 | 47 / 9 | 46 / 14 | 44 / 15 |
| RO0074A, 2026 | 19 | 14 / 7 | 15 / 5 | 18 / 29 | 16 / 24 |
| RO0075A, 2025 | 60 | 37 / 16 | 47 / 10 | 46 / 16 | 47 / 12 |
| RO0075A, 2026 | 35 | 18 / 3 | 23 / 7 | 29 / 12 | 27 / 12 |

![Backtest: our forecast, CAMS and the measured values through 2026](docs/img/backtest.png)

![Model comparison over both test years, and which inputs matter most](docs/img/models.png)

What we read from it:

- **The deep network wins once it gets the weather.** Chronos-2 with weather and CAMS is the most accurate
  model in all four station-years, 0.3 to 1.1 µg/m³ better than gradient boosting with the same inputs (the 90%
  interval of that gap excludes zero in three of four). On the measurements alone it loses to CAMS everywhere.
- **Why: it adapts to a cleaner year.** 2026 was cleaner at RO0074A (mean 11.7 µg/m³ against 14 to 16 before).
  Our gradient boosting, trained on the dirtier years, was 2.4 µg/m³ too high on average there, Chronos-2 only 0.3.
- **But it needs recent measurements,** which arrive three weeks late. Re-tested with three-week-old
  measurements ([reports/lag_check_PM25.md](reports/lag_check_PM25.md)), it loses most of its lead (MAE 3.4 to
  4.3) but still beats CAMS in all four station-years and matches or beats `gbm_mos`. It is the obvious next model
  for the daily job.
- **Our daily model (`gbm_mos`) against CAMS:** more accurate in 2025 at both stations and catches more bad days
  (46 against 36 to 37 of 60), but in the cleaner 2026 it raised more false alarms. CAMS and the mixing-layer
  height are its most important inputs.
- **The fair test costs little:** using the day-before weather forecast instead of the real weather changes the
  error by −0.12 to +0.25 µg/m³.
- **Caution:** the two stations are a few km apart and move together, and each test year has only 19 to 60 bad
  days, so the counts are noisy.

Full tables with RMSE, bias and intervals: [reports/backtest_PM25.md](reports/backtest_PM25.md).

## The dashboard

[app.py](app.py) is a Plotly Dash app. It only reads the small JSON files in `data/published/`, so it starts fast.

![The next four days: CAMS every day, our forecast for tomorrow at each station](docs/img/four-days.png)

- **Tomorrow:** the forecast per station against the WHO guideline (15) and the EU limit (25), next to CAMS.
- **Map:** live low-cost sensors, refreshed every 5 minutes, and the CAMS grid cell the model reads.
- **The next four days**, with the mixing-layer height for each.
- **How good is it?** The backtest charts above, per station.
- **Forecast log:** every published forecast next to CAMS, scored when the measurement arrives (from early
  January). Until then it shows the last 30 measured days of the backtest, labelled as such.

## Risks and limitations

| What could go wrong | What we do about it |
|---|---|
| Measurements arrive weeks late | The daily model needs none; scores fill in when data arrives |
| A data source goes down or changes | The job fails visibly in the Actions tab; the dashboard keeps the last forecast with its date |
| Rare extremes (long inversions, Saharan dust): tree models cannot go above what they have seen | Bias and bad days caught are reported on purpose |
| The city changes (heating, traffic, a moved station) and the model drifts | Retrained every morning; the live score shows if it gets worse |
| People read "within the EU limit" as "safe" | The WHO guideline is always shown next to the EU limit |
| A library update changes the forecast (two scikit-learn versions differed by up to 2 µg/m³ on single days) | Versions pinned in `requirements.txt` |
| The test is still slightly optimistic: no archive of day-ahead mixing-layer or CAMS forecasts exists, so those are same-day runs | The daily job logs the real CAMS forecast every day |

Also: the forecast day is the UTC day, the low-cost sensors are not corrected for humidity, and the stations'
exact location and type are not yet on the map.

## Next steps

- Run Chronos-2 with weather in the daily job (needs PyTorch in the GitHub Action).
- Correct the low-cost sensors against the official stations, so they give live measurements.
- Save the real day-ahead mixing-layer forecast every morning, to make the test fully fair.
- Add temperature inversions (temperature 1.5 km up minus at the ground) and heating-season inputs.
- Forecast PM10 too, and give a probability of a bad day instead of one number.

## Background

- Levei et al. (2020), [PM10 over a decade in Cluj-Napoca](https://www.mdpi.com/2076-3417/10/15/5331): higher
  in the cold season, with household heating the main winter source, and falling over the years.
- European Commission (December 2025), [referral of Romania to the EU Court of Justice](https://romania.representation.ec.europa.eu/news/comisia-decide-sa-trimita-romania-fata-curtii-de-justitie-uniunii-europene-pentru-nerespectarea-2025-12-11_ro)
  over too few monitoring points and data-quality targets missed, including for PM2.5.
- [CAMS national programme for Romania](https://atmosphere.copernicus.eu/romania): improving CAMS locally,
  as our model does.
- Şerban, Smădu and Cercel (2025), [Air pollution forecasting in Bucharest](https://arxiv.org/abs/2511.00532):
  hourly forecasts a few hours ahead at one station; tree ensembles do well there too.

## Repository layout

```
aq/                  the forecasting package
  config.py          stations, limits, paths
  data.py            downloads: EEA, CAMS and weather via Open-Meteo, Sensor.Community
  features.py        one row per target day, and which inputs each model may use
  models.py          baselines, gradient boosting, metrics, bootstrap
  deep.py            Chronos-2, and exactly what it may see for each forecast
  backtest.py        python -m aq.backtest   -> reports/, data/published/backtest_*.json
  lag_check.py       python -m aq.lag_check  -> Chronos-2 with three-week-old measurements
  forecast.py        python -m aq.forecast   -> forecasts/forecast_log.csv, data/published/latest.json
  score.py           python -m aq.score      -> measured values into the log
app.py, assets/      the dashboard
tests/               offline tests: no look-ahead, metrics, planted signal, dashboard renders
feasibility/         the first check of the data
docs/img/            screenshots for this README
.github/workflows/   the daily job;  render.yaml: the hosting setup
```

## Run it locally

Python 3.11 or newer.

```
pip install -r requirements.txt
pip install -r requirements-deep.txt   # only for the Chronos-2 backtest (about 1.2 GB)
python -m aq.backtest                  # or --no-deep to skip Chronos-2
python -m aq.forecast
python -m aq.score
python -m pytest
python app.py                          # then open http://127.0.0.1:8050
```

## Data attribution

Measurements: European Environment Agency. Air-quality model: Copernicus Atmosphere Monitoring Service, via
Open-Meteo. Weather: Open-Meteo (CC BY 4.0). Low-cost sensors: Sensor.Community (ODbL).
