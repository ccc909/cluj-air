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


def test_recent_check_counts_bad_days():
    # three made-up days: a bad day we catch and CAMS misses, a clean day, and a false alarm of ours
    bt = {"series": {"X": {"dates": ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"],
                           "observed": [30.0, 10.0, 12.0, None],
                           "gbm_mos": [28.0, 11.0, 26.0, 20.0],
                           "cams": [20.0, 10.0, 12.0, 20.0]}}}
    heading, intro, lines, table = app.recent_check(bt)
    text = lines.children[0].children
    assert "ours 1 of 1, CAMS 0 of 1" in text and "false alarms: ours 1, CAMS 0" in text
    rows = table.children.children[1].children
    assert len(rows) == 3 and rows[0].children[0].children == "2026-11-03"  # newest first, unmeasured day left out
    assert [r.children[5].children for r in rows] == ["CAMS", "CAMS", "Ours"]
    assert app.recent_check(None) == []
