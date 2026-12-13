# Decisions log

Decided by: Mihai Moldovan and Marc Grec.

## What we set out to do

On cold, still winter days in Cluj-Napoca, fine particulate matter (PM2.5) tends to build up near the ground.
In 2025, the two official monitoring stations recorded 60 and 61 days above the EU daily limit. Our goal was to
build a system that predicts every morning whether tomorrow's air quality will be poor, early enough for the
city to warn at-risk people. This log tracks the main decisions we made along the way.

## 1. Problem formulation

Instead of choosing one of the five suggested proposals, we focused on air quality in Cluj-Napoca while
following the same overall approach as Proposal 2 (baselines, gradient boosting, Chronos-2, and a daily
automated job). We chose this topic because winter smog in Cluj is a concrete local problem we deal with
ourselves, it maps cleanly to a daily warning decision, and all required data sources (EEA, CAMS, Open-Meteo,
and Sensor.Community) are public and updated daily without needing accounts or paid APIs.

We defined our client as the city hall's environment department rather than schools or parents of children
with asthma. Each afternoon, the department decides whether to send out a bad-air notice, which gives us a
single clear decision to evaluate the system against: warn or don't warn.

Our target is tomorrow's daily average PM2.5 concentration at the two official stations that measure it. Both
the EU limit (25 µg/m³) and the WHO guideline (15 µg/m³) are defined as daily averages, and fine particles
matter most for health. We dropped hourly forecasts because the limits are daily, left PM10 for later, and
dropped NO2, which had gaps and no data for 2023.

## 2. Data and features

We use official measurements from the European Environment Agency from 2023 onward, when both stations began
having almost complete data. A day is only counted if at least 75% of its hourly readings were measured.

The models take three groups of inputs:

* CAMS forecasts, the European operational air-quality forecast for Cluj-Napoca.
* Weather data, including the mixing-layer height (the height of the air layer that pollution mixes into;
  when it sits low on winter nights, smog builds up).
* Calendar features, specifically the time of year and day of the week.

Low-cost sensors are shown on the map only and are left out of the models, since they are uncorrected and tend
to read too high in humid air.

## 3. Evaluation setup

Forecasts are generated every morning at 05:00 UTC (07:00 local time in Cluj during winter) for the following
day, using only what is known at that moment. Early on, we saw how easily data leakage distorts results: when
our first test setup accidentally gave models one extra day of measurements, even the simplest baseline looked
much stronger than it really is. To prevent regressions, we added automated tests that fail if any model
accesses data from after the forecast time.

We evaluate over two full years in chronological order without shuffling, so no model ever learns from the
future. During testing, models receive the weather forecast made the day before rather than the weather that
actually happened, as they would in real life. In practice, this made almost no difference. The one gap is the
mixing-layer height and CAMS: no archive of their day-ahead forecasts exists, so for those we use same-day runs.

## 4. Metrics and uncertainty

We judge models first on how many bad days they catch and how many false alarms they raise, and only second on
average error. Because the client only cares about the warn / don't warn decision, average error alone can hide
problems: a model that predicts too low on average will miss bad days.

To estimate uncertainty, we resample whole weeks rather than individual days. Neighbouring days behave
similarly, so resampling single days would make our estimates look more certain than they actually are.

## 5. Models

We built up the models in stages:

* Baselines: Yesterday's value, the monthly average, and CAMS itself (the professional forecast we need to beat).
* Gradient boosting: Retrained every morning on all available history and kept small so it does not memorise
  noise.
* Chronos-2: A pretrained deep model evaluated with and without weather features. Because it is pretrained, it
  needs no training on our small dataset. With weather included, it was the most accurate model in every test
  year at both stations.

We also pinned all library versions after noticing that two versions of `scikit-learn` gave noticeably
different forecasts.

## 6. Going live

The live daily job uses gradient boosting with weather and CAMS inputs only. Even though Chronos-2 performed
best in offline tests, official measurements arrive around three weeks late, meaning no recent readings exist
at forecast time, and Chronos-2 relies on them. When we re-tested Chronos-2 with three-week-old measurements, it
lost most of its lead, though it still beat CAMS and was at least as good as our gradient boosting model.

Rather than setting up a database we did not need, a GitHub Action runs every morning and writes the forecasts
directly as files in the repository, and the dashboard on Render updates from them. Every prediction is stored
alongside the CAMS forecast and scored once the official measurement arrives.

Until the first live scores arrive (in January), the dashboard shows the last month of the test set, clearly
labelled as a test. Over that month, CAMS was closer on average, but our model caught more of the bad days
(only 7 bad days in total, so a small sample).

## 7. What we would do next

* Run Chronos-2 in the daily job, since it adapts better when a year is cleaner than previous ones.
* Correct the low-cost sensors so they can be used as a live input.
* Save the actual forecast of the mixing-layer height every morning to make the test setup completely fair.
* Extend forecasting to PM10 as well.
* Output the probability of a bad day rather than a single number.
