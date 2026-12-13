# What if the newest measurement is three weeks old?

Chronos-2 + weather given measurements up to 21 days before the target day, against the models that need no recent measurements. Mean absolute error in ug/m3; bad days caught / false alarms.

| Station, test | days | cams | gbm_mos | chronos_weather_lag21 | gain vs gbm_mos (90% interval) |
|---|---|---|---|---|---|
| RO0074A, test 2025 | 365 | 5.13 (36/17) | 4.43 (46/14) | 4.23 (44/13) | 0.2 (-0.19 to 0.59) |
| RO0074A, test 2026 (to 2026-11-22) | 318 | 3.53 (14/7) | 4.27 (18/29) | 3.41 (17/15) | 0.86 (0.4 to 1.33) |
| RO0075A, test 2025 | 363 | 4.89 (37/16) | 4.31 (47/16) | 4.32 (45/12) | -0.01 (-0.46 to 0.44) |
| RO0075A, test 2026 (to 2026-11-22) | 319 | 3.96 (18/3) | 3.79 (29/12) | 3.57 (27/5) | 0.23 (-0.11 to 0.55) |
