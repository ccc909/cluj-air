# Backtest: next-day daily mean PM2.5, Cluj-Napoca

Generated 2026-12-12 18:07 UTC. Last measured day: 2026-11-22. 'Over limit' = daily mean above 25.0 ug/m3.

How to read this:
- Test inputs are what was known the morning before: temperature, wind, rain and humidity are the forecasts
  made one day earlier. Two inputs are still a little optimistic: mixing-layer height is a same-day forecast
  (no day-ahead archive exists; see the sensitivity check), and past CAMS values are same-day CAMS runs.
- `persistence`, `chronos`, `chronos_weather` and `gbm_full` need the measurement from two days before.
  In operation the EEA feed for Romania runs weeks behind, so only `gbm_mos`, `cams` and `climatology`
  can run live; `gbm_mos` is the model the daily job uses.
- Chronos-2 is used zero-shot: it was never trained on our data. It was released in October 2025, so it
  cannot have seen the 2026 test year.
- The stations are a few km apart and move together: they are not independent evidence.

## RO0074A, test 2025

365 days scored, mean 15.3 ug/m3, 60 days over the limit.

| model | MAE | RMSE | bias | over-limit days caught | false alarms |
|---|---|---|---|---|---|
| persistence | 6.36 | 10.43 | 0.02 | 37 / 60 | 23 |
| climatology | 6.52 | 9.74 | 0.32 | 36 / 60 | 23 |
| cams | 5.13 | 8.88 | -1.2 | 36 / 60 | 17 |
| chronos | 5.67 | 8.89 | -0.66 | 35 / 60 | 15 |
| chronos_weather | 3.7 | 6.76 | -0.41 | 47 / 60 | 9 |
| gbm_mos | 4.43 | 7.55 | -0.14 | 46 / 60 | 14 |
| gbm_full | 4.44 | 7.72 | -0.5 | 44 / 60 | 15 |
| gbm_mos, actual weather (upper bound) | 4.55 | 7.74 | -0.38 | 45 / 60 | 14 |
| gbm_full, actual weather (upper bound) | 4.54 | 7.78 | -0.74 | 40 / 60 | 16 |

- MAE gain, gbm_full vs persistence: 1.92 ug/m3 (90% block-bootstrap interval 1.08 to 2.79).
- MAE gain, gbm_mos vs CAMS: 0.7 ug/m3 (90% block-bootstrap interval 0.31 to 1.12).
- MAE gain, chronos vs persistence: 0.69 ug/m3 (90% block-bootstrap interval 0.23 to 1.16).
- MAE gain, gbm_full vs chronos_weather: -0.74 ug/m3 (90% block-bootstrap interval -1.23 to -0.27).
- gbm_mos MAE if the mixing-layer forecast were off by a typical 0%: 4.43, 15%: 4.5, 30%: 4.59, 50%: 4.68.

## RO0074A, test 2026 (to 2026-11-22)

313 days scored, mean 11.7 ug/m3, 19 days over the limit.

| model | MAE | RMSE | bias | over-limit days caught | false alarms |
|---|---|---|---|---|---|
| persistence | 4.43 | 7.0 | 0.05 | 12 / 19 | 7 |
| climatology | 6.1 | 9.39 | 3.26 | 16 / 19 | 43 |
| cams | 3.53 | 6.46 | 0.05 | 14 / 19 | 7 |
| chronos | 3.95 | 6.83 | 0.3 | 11 / 19 | 6 |
| chronos_weather | 2.74 | 5.04 | 0.27 | 15 / 19 | 5 |
| gbm_mos | 4.29 | 7.26 | 2.35 | 18 / 19 | 29 |
| gbm_full | 3.85 | 6.88 | 1.72 | 16 / 19 | 24 |
| gbm_mos, actual weather (upper bound) | 4.04 | 7.24 | 1.62 | 16 / 19 | 22 |
| gbm_full, actual weather (upper bound) | 3.69 | 6.87 | 1.28 | 14 / 19 | 20 |

- MAE gain, gbm_full vs persistence: 0.58 ug/m3 (90% block-bootstrap interval -0.01 to 1.17).
- MAE gain, gbm_mos vs CAMS: -0.76 ug/m3 (90% block-bootstrap interval -1.43 to -0.11).
- MAE gain, chronos vs persistence: 0.49 ug/m3 (90% block-bootstrap interval 0.15 to 0.85).
- MAE gain, gbm_full vs chronos_weather: -1.11 ug/m3 (90% block-bootstrap interval -1.64 to -0.6).
- gbm_mos MAE if the mixing-layer forecast were off by a typical 0%: 4.29, 15%: 4.36, 30%: 4.52, 50%: 4.73.

## RO0075A, test 2025

361 days scored, mean 15.6 ug/m3, 60 days over the limit.

| model | MAE | RMSE | bias | over-limit days caught | false alarms |
|---|---|---|---|---|---|
| persistence | 6.41 | 10.81 | 0.06 | 37 / 60 | 24 |
| climatology | 6.68 | 10.11 | 0.7 | 35 / 60 | 24 |
| cams | 4.87 | 8.82 | -1.48 | 37 / 60 | 16 |
| chronos | 5.54 | 9.14 | -0.76 | 32 / 60 | 16 |
| chronos_weather | 3.82 | 7.21 | -0.74 | 47 / 60 | 10 |
| gbm_mos | 4.3 | 7.82 | -0.17 | 46 / 60 | 16 |
| gbm_full | 4.29 | 7.79 | -0.08 | 47 / 60 | 12 |
| gbm_mos, actual weather (upper bound) | 4.3 | 7.82 | -0.35 | 45 / 60 | 18 |
| gbm_full, actual weather (upper bound) | 4.28 | 7.71 | -0.21 | 45 / 60 | 11 |

- MAE gain, gbm_full vs persistence: 2.12 ug/m3 (90% block-bootstrap interval 1.36 to 2.85).
- MAE gain, gbm_mos vs CAMS: 0.57 ug/m3 (90% block-bootstrap interval 0.17 to 0.95).
- MAE gain, chronos vs persistence: 0.87 ug/m3 (90% block-bootstrap interval 0.47 to 1.29).
- MAE gain, gbm_full vs chronos_weather: -0.46 ug/m3 (90% block-bootstrap interval -0.95 to -0.01).
- gbm_mos MAE if the mixing-layer forecast were off by a typical 0%: 4.3, 15%: 4.33, 30%: 4.4, 50%: 4.51.

## RO0075A, test 2026 (to 2026-11-22)

315 days scored, mean 14.5 ug/m3, 35 days over the limit.

| model | MAE | RMSE | bias | over-limit days caught | false alarms |
|---|---|---|---|---|---|
| persistence | 5.52 | 9.29 | -0.01 | 19 / 35 | 16 |
| climatology | 5.7 | 10.52 | 0.79 | 25 / 35 | 34 |
| cams | 4.0 | 8.48 | -2.65 | 18 / 35 | 3 |
| chronos | 4.78 | 8.97 | -0.83 | 15 / 35 | 8 |
| chronos_weather | 3.28 | 6.92 | -0.81 | 23 / 35 | 7 |
| gbm_mos | 3.82 | 8.13 | -0.28 | 29 / 35 | 12 |
| gbm_full | 3.58 | 8.18 | -0.65 | 27 / 35 | 12 |
| gbm_mos, actual weather (upper bound) | 3.81 | 8.57 | -0.74 | 25 / 35 | 11 |
| gbm_full, actual weather (upper bound) | 3.51 | 8.38 | -0.93 | 26 / 35 | 9 |

- MAE gain, gbm_full vs persistence: 1.94 ug/m3 (90% block-bootstrap interval 1.43 to 2.47).
- MAE gain, gbm_mos vs CAMS: 0.18 ug/m3 (90% block-bootstrap interval -0.21 to 0.6).
- MAE gain, chronos vs persistence: 0.74 ug/m3 (90% block-bootstrap interval 0.49 to 0.99).
- MAE gain, gbm_full vs chronos_weather: -0.3 ug/m3 (90% block-bootstrap interval -0.67 to 0.04).
- gbm_mos MAE if the mixing-layer forecast were off by a typical 0%: 3.82, 15%: 3.93, 30%: 4.02, 50%: 4.26.
