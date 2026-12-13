"""The dashboard builds its layout and every callback output from the committed data, without network."""
import os

os.environ["AQ_NO_LIVE"] = "1"

import app  # noqa: E402

# A made-up sensor, so the test does not depend on whether Sensor.Community answered during the morning job
SENSOR = {"id": 1, "type": "SDS011", "lat": 46.77, "lon": 23.6, "pm25": 12.0, "pm10": 20.0,
          "timestamp_utc": "2026-12-13 05:00:00"}


def test_layout_and_callbacks_render():
    app.serve_layout()
    fig, chip, _ = app.refresh_map(0, 0, [SENSOR])
    assert len(fig.data) >= 2 and "snapshot" in chip  # no live thread, so the morning snapshot is used
    days = app.outlook_days(app.load("latest.json")).children  # four day cards, tomorrow's marked
    assert 1 <= len(days) <= 4 and sum(d.className == "day target" for d in days) == 1
    fig, chip, sub = app.refresh_map(0, 0, [])            # no sensors at all: the page still renders and says so
    assert chip == "Sensors unavailable" and "unavailable" in sub
    for st in app.load("backtest_PM25.json")["series"]:
        out = app.station_views(st)
        assert len(out) == 8 and out[0].data and out[5].data
