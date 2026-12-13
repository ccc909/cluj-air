"""Cluj-Napoca air-quality dashboard (Plotly Dash).

    python app.py              # local: http://127.0.0.1:8050
    gunicorn app:server        # production (see render.yaml)

The app reads the small JSON files that the daily job writes to data/published/. The only live request is
to Sensor.Community for the map, cached for five minutes and shared by all visitors.
"""
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html
from plotly.subplots import make_subplots

from aq import config as C
from aq.data import sensor_community_sensors, summarize_sensors

# ---------------------------------------------------------------- colours (validated categorical slots)
# Charts never put DEEP next to MEASURED: that pair fails the colour-blind check (scripts/validate_palette.js).
INK, INK2 = "#0d2a44", "#4f6a85"
GRID = "rgba(13,42,68,0.08)"
MEASURED, OURS, CAMS, DEEP = "#257de0", "#f47230", "#00b894", "#6a4ce2"
BASELINE, CRITICAL, MIXING = "#9aabbd", "#dc3c3d", "#6f9fca"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = [[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)]
SEQ_MARKERS = [[i / 4, c] for i, c in enumerate(["#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])]
WHO, LIMIT = 15.0, C.DAILY_LIMIT["PM2.5"]
GRAPH = {"displayModeBar": False, "responsive": True}
MAP_HEIGHT = 510

FEATURE_NAMES = {
    "cams": "CAMS model value", "blh": "Mixing-layer height", "blh_min": "Mixing layer, night minimum",
    "t2m": "Temperature", "rh": "Humidity", "wind": "Wind speed", "precip": "Rain",
    "doy_cos": "Time of year (cos)", "doy_sin": "Time of year (sin)", "dow": "Day of week",
    "obs_lag2": "Measured 2 days before", "obs_lag3": "Measured 3 days before",
    "obs_lag7": "Measured a week before", "obs_mean7": "7-day measured mean",
}
# (key, label, colour, needs the measurement from two days before, so it cannot run while the EEA feed lags)
MODEL_NAMES = [("persistence", "Persistence", BASELINE, True), ("climatology", "Monthly average", BASELINE, False),
               ("cams", "CAMS", CAMS, False), ("chronos", "Chronos-2", DEEP, True),
               ("chronos_weather", "Chronos-2 + weather", DEEP, True), ("gbm_mos", "Our model", OURS, False),
               ("gbm_full", "Ours + measurements", OURS, True)]


# ---------------------------------------------------------------- data loading (cached by file time)
_files: dict = {}


def load(name: str):
    path = C.PUBLISHED / name
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if name not in _files or _files[name][0] != mtime:
        _files[name] = (mtime, json.loads(path.read_text(encoding="utf-8")))
    return _files[name][1]


_live = {"t": 0.0, "sensors": None}


def _refresh_live_forever():
    """Background thread: Sensor.Community can take 10+ seconds to answer, so no request ever waits on it."""
    while True:
        fresh = sensor_community_sensors()
        if fresh:
            _live.update(t=time.time(), sensors=fresh)
        time.sleep(300 if fresh else 60)


if os.environ.get("AQ_NO_LIVE") != "1":  # tests and CI run without network calls from the app
    threading.Thread(target=_refresh_live_forever, daemon=True).start()


def live_sensors(fallback: list) -> tuple[list, bool]:
    """Latest live readings if they are less than 15 minutes old, else the snapshot from the morning job."""
    if _live["sensors"] and time.time() - _live["t"] < 900:
        return _live["sensors"], True
    return fallback or [], False


# ---------------------------------------------------------------- small helpers

def nice_day(d: str) -> str:
    x = datetime.strptime(d[:10], "%Y-%m-%d")
    return f"{x:%a} {x.day} {x:%b}"


def status(v: float) -> tuple[str, str, str]:
    if v > LIMIT:
        return "critical", "!", f"Above the EU 2030 daily limit ({LIMIT:g})"
    if v > WHO:
        return "warning", "!", f"Above the WHO daily guideline ({WHO:g})"
    return "good", "✓", f"Within the WHO daily guideline ({WHO:g})"


def style(fig: go.Figure, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=52, r=18, t=36 if legend else 12, b=40),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family='"Segoe UI", system-ui, sans-serif', size=12, color=INK2),
        hoverlabel=dict(bgcolor="rgba(255,255,255,0.96)", bordercolor="rgba(13,42,68,0.18)", font=dict(color=INK, size=12)),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)", font=dict(color=INK2)),
        showlegend=legend,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor="rgba(13,42,68,0.18)", zeroline=False, tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK2))
    return fig


def card(*children, cls: str = "", **kw):
    return html.Div(list(children), className=f"glass card {cls}".strip(), **kw)


def title(text: str, sub=""):
    # an empty Dash component is falsy, so test for the empty string explicitly
    has_sub = not (isinstance(sub, str) and sub == "")
    return html.Div([html.H2(text), html.P(sub, className="sub") if has_sub else None])


# ---------------------------------------------------------------- figures

def outlook_figure(latest: dict) -> go.Figure:
    o = (latest or {}).get("outlook")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.07)
    if not o:
        return style(fig, 340, legend=False)
    target = pd.Timestamp(latest["target_date"])
    day_end = target + pd.Timedelta(days=1)
    fig.add_vrect(x0=target, x1=day_end, fillcolor="rgba(244,114,48,0.13)", line_width=0,
                  layer="below", row="all", col=1)
    cams = pd.Series(o["cams"], index=pd.to_datetime(o["time"]))
    fig.add_trace(go.Scatter(x=cams.index, y=cams.values, name="CAMS hourly", mode="lines",
                             line=dict(color=CAMS, width=1.5), fill="tozeroy", fillcolor="rgba(0,184,148,0.08)",
                             hovertemplate="%{y:.1f} µg/m³<extra>CAMS hourly</extra>"), 1, 1)
    # Our forecast is a daily mean, so set it next to CAMS's daily mean, not next to the hourly peaks.
    # One flat segment per whole UTC day; the None between days stops plotly joining them with a vertical line.
    xs, ys = [], []
    for day, vals in cams.groupby(cams.index.floor("D")):
        if len(vals) == 24:
            xs += [day, day + pd.Timedelta(days=1), None]
            ys += [vals.mean(), vals.mean(), None]
    fig.add_trace(go.Scatter(x=xs, y=ys, name="CAMS daily mean", mode="lines", line=dict(color=CAMS, width=2.5, dash="dot"),
                             hovertemplate="%{y:.1f} µg/m³<extra>CAMS daily mean</extra>"), 1, 1)
    fc = sorted(latest["forecasts"], key=lambda f: f["forecast"], reverse=True)
    for i, f in enumerate(fc):
        fig.add_trace(go.Scatter(x=[target, day_end], y=[f["forecast"]] * 2, mode="lines", line=dict(color=OURS, width=3),
                                 name="Our daily mean", legendgroup="ours", showlegend=i == 0,
                                 hovertemplate=f"{f['station']}: {f['forecast']:.1f} µg/m³<extra>Our daily mean</extra>"), 1, 1)
        # the highest label sits above its line and every other one below its own, so two labels never overlap
        fig.add_annotation(x=target, y=f["forecast"], text=f"{f['station']} {f['forecast']:.1f}", showarrow=False,
                           xanchor="left", xshift=4, yanchor="bottom" if i == 0 else "top", yshift=2 if i == 0 else -2,
                           bgcolor="rgba(255,255,255,0.85)", borderpad=1, font=dict(size=11, color=INK), row=1, col=1)
    # limit labels sit in the right margin (named as on the forecast card), so they never run into the forecast labels
    for y, name in [(LIMIT, f"{LIMIT:g} EU"), (WHO, f"{WHO:g} WHO")]:
        fig.add_hline(y=y, line=dict(color=INK2, width=1.5, dash="dash"), row=1, col=1)
        fig.add_annotation(x=1, xref="paper", xanchor="left", xshift=4, y=y, yref="y", text=name, showarrow=False,
                           font=dict(size=10, color=INK2))
    fig.add_trace(go.Scatter(x=o["blh_time"], y=o["blh"], name="Mixing-layer height", mode="lines",
                             line=dict(color=MIXING, width=2), fill="tozeroy", fillcolor="rgba(111,159,202,0.12)",
                             hovertemplate="%{y:.0f} m<extra>Mixing layer</extra>"), 2, 1)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    fig.add_vline(x=now, line=dict(color="rgba(13,42,68,0.35)", width=1))
    fig.add_annotation(x=now, y=0.02, yref="y domain", text="now", showarrow=False, xanchor="right", xshift=-3,
                       font=dict(size=11, color=INK2), yanchor="bottom", row=1, col=1)
    fig.add_annotation(x=target + pd.Timedelta(hours=12), y=0.98, yref="y domain", text=f"{target:%a %d %b}",
                       showarrow=False, font=dict(size=11, color=INK2), yanchor="top", row=1, col=1)
    fig.update_yaxes(title_text="PM2.5 (µg/m³)", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="metres", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title_text="Time (UTC; Cluj is UTC+2 in winter)", title_font=dict(size=11), row=2, col=1)
    fig.update_layout(hovermode="x unified")
    style(fig, 360)
    fig.update_layout(margin=dict(b=52, r=50))
    return fig


def map_figure(sensors: list, live: bool = False) -> go.Figure:
    fig = go.Figure()
    c, h = C.CAMS_CELL, C.CAMS_CELL["size_deg"] / 2
    fig.add_trace(go.Scattermap(
        lat=[c["lat"] - h, c["lat"] - h, c["lat"] + h, c["lat"] + h, c["lat"] - h],
        lon=[c["lon"] - h, c["lon"] + h, c["lon"] + h, c["lon"] - h, c["lon"] - h],
        mode="lines", fill="toself", fillcolor="rgba(25,181,216,0.07)", line=dict(color="rgba(25,140,200,0.55)", width=2),
        name="CAMS grid cell the model reads", hoverinfo="name"))
    stations = [(k, v) for k, v in C.STATION_INFO.items() if v.get("lat") is not None]
    if stations:
        fig.add_trace(go.Scattermap(lat=[v["lat"] for _, v in stations], lon=[v["lon"] for _, v in stations],
                                    mode="markers+text", marker=dict(size=20, color=OURS), text=[k for k, _ in stations],
                                    textposition="top right", name="Official stations",
                                    hovertemplate="<b>%{text}</b><extra>Official station</extra>"))
    if sensors:
        pm = [s["pm25"] for s in sensors]
        fig.add_trace(go.Scattermap(lat=[s["lat"] for s in sensors], lon=[s["lon"] for s in sensors], mode="markers",
                                    marker=dict(size=21, color="white", opacity=0.9), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scattermap(
            lat=[s["lat"] for s in sensors], lon=[s["lon"] for s in sensors], mode="markers",
            marker=dict(size=15, color=pm, colorscale=SEQ_MARKERS, cmin=0, cmax=40,
                        colorbar=dict(title=dict(text="PM2.5<br>µg/m³", font=dict(size=11, color=INK2)), thickness=10,
                                      len=0.45, x=0.985, xanchor="right", y=0.04, yanchor="bottom",
                                      bgcolor="rgba(255,255,255,0.75)", tickfont=dict(size=10, color=INK2),
                                      tickvals=[0, 10, 20, 30, 40], ticktext=["0", "10", "20", "30", "40+"])),
            customdata=[[s["id"], s["pm10"] if s["pm10"] is not None else "–", s["type"], s["timestamp_utc"][11:16]] for s in sensors],
            hovertemplate="<b>Sensor %{customdata[0]}</b><br>PM2.5 %{marker.color:.1f} µg/m³<br>PM10 %{customdata[1]} µg/m³"
                          "<br>%{customdata[2]} · %{customdata[3]} UTC<extra></extra>",
            name="Low-cost sensors, live" if live else "Low-cost sensors, morning snapshot"))
    fig.update_layout(map=dict(style="carto-voyager", center=dict(lat=46.765, lon=23.6), zoom=11.3), uirevision="keep",
                      margin=dict(l=0, r=0, t=0, b=0), height=MAP_HEIGHT, paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(x=0.015, y=0.03, xanchor="left", yanchor="bottom", bgcolor="rgba(255,255,255,0.82)",
                                  bordercolor="rgba(255,255,255,1)", borderwidth=1, font=dict(size=11, color=INK)),
                      font=dict(family='"Segoe UI", system-ui, sans-serif'))
    return fig


def backtest_figure(s: dict) -> go.Figure:
    fig = go.Figure()
    for key, name, color in [("observed", "Measured", MEASURED), ("gbm_mos", "Our model", OURS), ("cams", "CAMS", CAMS)]:
        fig.add_trace(go.Scatter(x=s["dates"], y=s[key], name=name, mode="lines", line=dict(color=color, width=2),
                                 hovertemplate="%{y:.1f}<extra>" + name + "</extra>"))
    fig.add_hline(y=LIMIT, line=dict(color=INK2, width=1.5, dash="dash"), annotation_text=f"EU 2030 daily limit · {LIMIT:g}",
                  annotation_position="top right", annotation_bgcolor="rgba(255,255,255,0.75)",
                  annotation_font=dict(size=11, color=INK2))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(rangeselector=dict(buttons=[dict(count=1, label="1 month", step="month", stepmode="backward"),
                                                 dict(count=3, label="3 months", step="month", stepmode="backward"),
                                                 dict(step="all", label="All 2026")],
                                        x=1, xanchor="right", y=1.02, yanchor="bottom", bgcolor="rgba(255,255,255,0.7)",
                                        activecolor="#bfe6fb", font=dict(size=11, color=INK)))
    fig.update_yaxes(title_text="PM2.5 daily mean (µg/m³)", rangemode="tozero")
    style(fig, 360)
    # legend under the chart, so the zoom buttons at the top never cover it on a narrow screen
    fig.update_layout(legend=dict(y=-0.17, yanchor="top"), margin=dict(t=34, b=74))
    return fig


def models_figure(res_by_fold: dict) -> go.Figure:
    folds = list(res_by_fold.items())
    fig = make_subplots(rows=1, cols=len(folds), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[("Test year " + k.replace("test ", "")).split(" (")[0] for k, _ in folds])
    for j, (_, res) in enumerate(folds, start=1):
        rows = [m for m in MODEL_NAMES if m[0] in res]
        mae = [res[k]["mae"] for k, *_ in rows]
        live = ["runs live today" if not needs else "needs measurements from 2 days before" for *_, needs in rows]
        fig.add_trace(go.Bar(
            x=mae, y=[n for _, n, *_ in rows], orientation="h", customdata=live, width=0.62,
            marker=dict(color=[c for _, _, c, _ in rows], line=dict(color="white", width=1),
                        pattern=dict(shape=["/" if needs else "" for *_, needs in rows], fgcolor="white", size=6, solidity=0.25)),
            text=[f"{v:.2f}" for v in mae], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:.2f} µg/m³ mean absolute error<br>%{customdata}<extra></extra>"), 1, j)
    # one scale for both years, so bar lengths compare across years too
    top = max(res[k]["mae"] for _, res in folds for k, *_ in MODEL_NAMES if k in res)
    fig.update_xaxes(range=[0, top * 1.22])
    fig.update_layout(barcornerradius=4)
    fig.update_annotations(font=dict(size=12, color=INK2))
    fig.add_annotation(text="Mean absolute error (µg/m³), lower is better<br>Striped: needs the measurement from two days before",
                       x=0.5, y=-0.11, xref="paper", yref="paper", showarrow=False, font=dict(size=11, color=INK2), yanchor="top")
    style(fig, 360, legend=False)
    fig.update_layout(margin=dict(t=34, b=58))
    return fig


def drivers_figure(imp: dict) -> go.Figure:
    items = sorted(imp.items(), key=lambda kv: kv[1][0])[-8:]
    fig = go.Figure(go.Bar(
        x=[v[0] for _, v in items], y=[FEATURE_NAMES.get(k, k) for k, _ in items], orientation="h",
        marker=dict(color=OURS), width=0.56,
        error_x=dict(type="data", array=[v[1] for _, v in items], color="rgba(13,42,68,0.35)", thickness=1.2, width=3),
        hovertemplate="Shuffling %{y} adds %{x:.2f} µg/m³ to the error<extra></extra>"))
    fig.update_layout(barcornerradius=4)
    fig.update_xaxes(title_text="Extra error when shuffled (µg/m³)")
    return style(fig, 360, legend=False)


def calendar_figure(daily: dict, st: str) -> go.Figure:
    s = pd.Series(daily["observed"][st], index=pd.to_datetime(daily["dates"]))
    years = sorted(s.index.year.unique())
    z, text = [], []
    for y in years:
        row, trow = [None] * 366, [""] * 366
        for d, v in s[s.index.year == y].items():
            col = pd.Timestamp(2024, d.month, d.day).day_of_year - 1  # 2024 is a leap year: 29 Feb gets its own column
            row[col] = v
            trow[col] = f"{d:%a} {d.day} {d:%b %Y}"
        z.append(row)
        text.append(trow)
    month_starts = [pd.Timestamp(2024, m, 1).day_of_year for m in range(1, 13)]
    fig = go.Figure(go.Heatmap(
        z=z, x=list(range(1, 367)), y=[str(y) for y in years], text=text, colorscale=SEQ, zmin=0, zmax=50, ygap=4,
        colorbar=dict(thickness=10, len=0.9, tickvals=[0, WHO, LIMIT, 50], ticktext=["0", "15 WHO", "25 EU", "50+"],
                      tickfont=dict(size=10, color=INK2)),
        hovertemplate="%{text}<br>%{z:.1f} µg/m³<extra></extra>", hoverongaps=False))
    fig.update_xaxes(tickvals=month_starts, ticktext=[pd.Timestamp(2023, m, 1).strftime("%b") for m in range(1, 13)],
                     showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return style(fig, 300, legend=False)


def mixing_figure(daily: dict, st: str) -> tuple[go.Figure, float]:
    df = pd.DataFrame({"pm": daily["observed"][st], "blh": daily["blh"], "date": daily["dates"]}).dropna()
    df = df[df["blh"] > 0]
    rho = float(df["pm"].corr(df["blh"], method="spearman"))
    fig = go.Figure()
    for over, name, color, op in [(False, "Days within the limit", MEASURED, 0.4), (True, "Days over the EU limit", CRITICAL, 0.85)]:
        d = df[(df["pm"] > LIMIT) == over]
        fig.add_trace(go.Scatter(x=d["blh"], y=d["pm"], mode="markers", name=name, customdata=d["date"],
                                 marker=dict(color=color, size=7, opacity=op, line=dict(color="white", width=1)),
                                 hovertemplate="%{customdata}<br>mixing layer %{x:.0f} m<br>PM2.5 %{y:.1f} µg/m³<extra></extra>"))
    fig.update_xaxes(type="log", title_text="Daily mean mixing-layer height (m, log scale)",
                     tickvals=[20, 50, 100, 200, 500, 1000, 2000], ticktext=["20", "50", "100", "200", "500", "1k", "2k"])
    fig.update_yaxes(title_text="PM2.5 daily mean (µg/m³)", rangemode="tozero")
    return style(fig, 300), rho


# ---------------------------------------------------------------- layout pieces

def header(latest: dict, last_obs: str):
    snap = summarize_sensors((latest or {}).get("sensors", []))
    first = f"{snap['n_sensors']} sensors · snapshot {snap['timestamp_utc'][11:16]} UTC" if snap else "Sensors loading…"
    chips = [html.Span([html.Span(className="dot live"), html.Span(first, id="live-chip")], className="chip")]
    if latest:
        chips.insert(0, html.Span([html.Span(className="dot info"),
                                   f"Forecast issued {nice_day(latest['issued_utc'])}, {latest['issued_utc'][11:16]} UTC"], className="chip"))
    if last_obs:
        chips.append(html.Span([html.Span(className="dot lag"), f"Official data up to {nice_day(last_obs)}"], className="chip"))
    return html.Div(className="header", children=[
        html.Img(src=app.get_asset_url("logo.svg"), className="logo", alt=""),  # Cluj skyline under a clear sky
        html.Div(className="titles", children=[
            html.H1("Cluj-Napoca Air"),
            html.P("Tomorrow's fine-particle (PM2.5) forecast for the city, published every morning."),
        ]),
        html.Div(chips, className="chips"),
    ])


def meter(v: float, labels: bool = True, cls: str = "", who: str = "ours", bar: bool = False):
    """A 0 to 40+ µg/m³ scale with the WHO and EU marks. Default: coloured zones with a line at the value.
    bar=True: a plain filled bar whose length is the value (used in the small day cards)."""
    pos = lambda x: f"{min(max(x, 0), 40) / 40 * 100:.1f}%"
    value = (html.Div(className=f"fill {who}", style={"width": pos(v)}, title=f"{v:.1f} µg/m³") if bar
             else html.Div(className=f"marker {who}", style={"left": pos(v)}, title=f"{v:.1f} µg/m³"))
    return html.Div(className=" ".join(c for c in ["meter", "bar" if bar else "", cls] if c), children=[
        value,
        html.Div(className="tick", style={"left": pos(WHO)}, children=html.Span("15 WHO") if labels else None),
        html.Div(className="tick", style={"left": pos(LIMIT)}, children=html.Span("25 EU") if labels else None),
    ])


SHORT_STATUS = {"good": "within the WHO guideline", "warning": "above the WHO guideline", "critical": "above the EU limit"}


def outlook_days(latest: dict):
    """One small card per day: our forecast (tomorrow only), the CAMS daily mean, and the mixing layer."""
    o = (latest or {}).get("outlook")
    if not o:
        return html.P("No outlook published yet.", className="note")
    target = pd.Timestamp(latest["target_date"])
    cams = pd.Series(o["cams"], index=pd.to_datetime(o["time"]))
    blh = pd.Series(o["blh"], index=pd.to_datetime(o["blh_time"]))
    tiles = []
    for day, vals in cams.groupby(cams.index.floor("D")):
        if len(vals) < 24:  # only whole days, so every number is a true daily mean
            continue
        rows = []
        ours = [f for f in latest["forecasts"]] if day == target else []
        for f in ours:
            rows += [html.Div(className="vrow", children=[html.Span([html.I(className="sw ours"), f"Ours, {f['station']}"]),
                                                          html.B(f"{f['forecast']:.1f}")]),
                     meter(f["forecast"], labels=False, cls="slim", bar=True)]
        rows += [html.Div(className="vrow", children=[html.Span([html.I(className="sw cams"), "CAMS"]), html.B(f"{vals.mean():.1f}")]),
                 meter(vals.mean(), labels=True, cls="slim labelled", who="cams", bar=True)]
        headline = max([f["forecast"] for f in ours] or [vals.mean()])  # a warning goes out if any station is over
        cls, icon, _ = status(headline)
        b = blh[blh.index.floor("D") == day]
        tag = "tomorrow" if day == target else "today" if day == target - pd.Timedelta(days=1) else ""
        tiles.append(html.Div(className="day target" if ours else "day", children=[
            html.Div(className="day-head", children=[html.Span(f"{day:%a} {day.day} {day:%b}"),
                                                     html.Span(tag, className="tag") if tag else None]),
            html.Div([html.I(icon, **{"aria-hidden": "true"}), f"{'Our forecast' if ours else 'CAMS'}: {SHORT_STATUS[cls]}"],
                     className=f"status {cls}"),
            *rows,
            html.Div(className="mix", children=(f"Mixing layer {b.mean():.0f} m, at night {b.min():.0f} m" if len(b) else "")),
        ]))
    return html.Div(tiles[:4], className="days")


def tomorrow_card(latest: dict):
    if not latest:
        return card(title("Tomorrow", "No forecast published yet."), cls="tomorrow")
    rows = []
    for f in latest["forecasts"]:
        cls, icon, text = status(f["forecast"])
        rows.append(html.Div(className="station", children=[
            html.Div(className="station-head", children=[html.Span(f"Station {f['station']}"),
                                                         html.Span(f"CAMS forecast {f['cams_forecast']:.1f}" if f["cams_forecast"] is not None else "")]),
            html.Div([f"{f['forecast']:.1f}", html.Small("µg/m³")], className="big"),
            html.Div([html.I(icon, **{"aria-hidden": "true"}), text], className=f"status {cls}"),
            meter(f["forecast"]),
        ]))
    w = latest.get("weather_tomorrow", {})
    minis = [("Temperature", f"{round(w['t2m'])} °C" if "t2m" in w else "–"),
             ("Wind", f"{round(w['wind'])} km/h" if "wind" in w else "–"),
             ("Mixing layer", f"{round(w['blh'])} m" if "blh" in w else "–")]
    used = {f["model"] for f in latest["forecasts"]}
    model_text = ("Model: weather + CAMS, because the newest official measurements are weeks old."
                  if used == {"gbm_mos"} else "Model: weather + CAMS + recent measurements.")
    return card(
        html.Div("Tomorrow · daily mean PM2.5", className="eyebrow"),
        html.H2(nice_day(latest["target_date"]), style={"fontSize": "24px"}),
        *rows,
        html.Div([html.Div([html.Div(k, className="k"), html.Div(v, className="v")], className="mini") for k, v in minis],
                 className="mini-row"),
        html.P(model_text + " A low mixing layer traps pollution near the ground.", className="note", style={"marginTop": "10px"}),
        cls="tomorrow")


def how_it_works():
    steps = [("Collect", "Hourly PM2.5 from the official EEA stations, the CAMS air-quality model and weather from Open-Meteo."),
             ("Learn", "A gradient-boosting model is retrained every morning on about 1,400 days of history."),
             ("Forecast", "Every morning at 05:00 UTC (07:00 in Cluj in winter) it publishes tomorrow's daily mean for each station."),
             ("Check", "When the official measurement arrives, each forecast is scored next to CAMS's own forecast.")]
    return html.Div(className="grid steps", children=[
        html.Div(className="glass step", children=[html.Div(str(i), className="num"), html.H3(t), html.P(p)])
        for i, (t, p) in enumerate(steps, start=1)])


def log_table(hist: dict):
    if not hist or not hist.get("rows"):
        return html.P("No forecasts logged yet.", className="note")
    rows = sorted(hist["rows"], key=lambda r: (r["target_date"], r["station"]), reverse=True)[:30]
    fmt = lambda v: "–" if v is None else f"{v:.1f}"
    return html.Div(className="scroll", children=html.Table(className="log", children=[
        html.Thead(html.Tr([html.Th("For day", className="l"), html.Th("Station", className="l"), html.Th("Our forecast"),
                            html.Th("CAMS"), html.Th("Measured"), html.Th("Model", className="l")])),
        html.Tbody([html.Tr([html.Td(r["target_date"], className="l"), html.Td(r["station"], className="l"),
                             html.Td(fmt(r["forecast"])), html.Td(fmt(r["cams_forecast"])), html.Td(fmt(r["observed"])),
                             html.Td("with measurements" if r["model"] == "gbm_full" else "weather + CAMS", className="l")])
                    for r in rows])]))


def recent_check(bt: dict, n: int = 30):
    """The last n measured days from the backtest: what the model would have said each morning, next to CAMS and
    the measurement. These are backtest forecasts (made afterwards with only what was known the day before), not
    published ones, so they are shown apart from the live log."""
    if not bt:
        return []
    rows, lines = [], []
    for st, s in bt["series"].items():
        days = [i for i, v in enumerate(s["observed"]) if v is not None
                and s["gbm_mos"][i] is not None and s["cams"][i] is not None][-n:]
        if not days:
            continue
        obs = [s["observed"][i] for i in days]
        ours = [s["gbm_mos"][i] for i in days]
        cams = [s["cams"][i] for i in days]
        mae = lambda f: sum(abs(a - b) for a, b in zip(f, obs)) / len(obs)
        bad = [k for k, v in enumerate(obs) if v > LIMIT]
        caught = lambda f: sum(f[k] > LIMIT for k in bad)
        false = lambda f: sum(f[k] > LIMIT and obs[k] <= LIMIT for k in range(len(obs)))
        lines.append(f"{st}: average error ours {mae(ours):.1f}, CAMS {mae(cams):.1f} µg/m³. "
                     f"Bad days caught: ours {caught(ours)} of {len(bad)}, CAMS {caught(cams)} of {len(bad)}; "
                     f"false alarms: ours {false(ours)}, CAMS {false(cams)}.")
        for i, o, f, c in zip(days, obs, ours, cams):
            closer = "Tie" if abs(f - o) == abs(c - o) else ("Ours" if abs(f - o) < abs(c - o) else "CAMS")
            rows.append((s["dates"][i], st, f, c, o, closer))
    if not rows:
        return []
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    first, last = min(r[0] for r in rows), max(r[0] for r in rows)
    table = html.Div(className="scroll", children=html.Table(className="log", children=[
        html.Thead(html.Tr([html.Th("Day", className="l"), html.Th("Station", className="l"), html.Th("Our forecast"),
                            html.Th("CAMS"), html.Th("Measured"), html.Th("Closer", className="l")])),
        html.Tbody([html.Tr([html.Td(d, className="l"), html.Td(st, className="l"), html.Td(f"{f:.1f}"),
                             html.Td(f"{c:.1f}"), html.Td(f"{o:.1f}"), html.Td(closer, className="l")])
                    for d, st, f, c, o, closer in rows])]))
    return [
        html.H3(f"Until then: the last {n} measured days, from the backtest", className="sub"),
        html.P(f"What the model would have forecast each morning from {pd.Timestamp(first):%d %b} to {pd.Timestamp(last):%d %b %Y}, using only "
               "what was known the day before (including the weather forecast). Made afterwards, not published at the "
               f"time. A bad day is a daily mean over {LIMIT:g} µg/m³.", className="note"),
        html.Ul([html.Li(t) for t in lines], className="note check-lines"),
        table,
    ]


def serve_layout():
    latest, hist, bt = load("latest.json"), load("history.json"), load("backtest_PM25.json")
    stations = list(bt["series"]) if bt else C.STATIONS["PM2.5"]
    last_obs = bt["summary"]["last_observation"] if bt else None
    n_scored = hist.get("n_scored", 0) if hist else 0
    return html.Div([
        html.Div([html.Span() for _ in range(6)], className="bubbles", **{"aria-hidden": "true"}),
        html.Div(className="page", children=[
            header(latest, last_obs),
            html.Div(className="grid hero-row", children=[
                tomorrow_card(latest),
                html.Div(className="glass map-card", children=[
                    html.Div(className="map-caption", children=[
                        html.H2("Right now in Cluj-Napoca"),
                        html.P(id="map-sub", children="Low-cost sensors, refreshed every 5 minutes. Hover a dot for its reading.")]),
                    dcc.Graph(id="map", figure=map_figure((latest or {}).get("sensors", [])),
                              config={**GRAPH, "scrollZoom": False}, style={"height": f"{MAP_HEIGHT}px"}),
                ]),
            ]),
            card(title("The next four days", "Daily mean PM2.5. Our model forecasts tomorrow at each station; CAMS, the European "
                       "air-quality model, covers every day. A low mixing layer (the air that pollution mixes into) means dirtier air."),
                 outlook_days(latest),
                 html.Details([html.Summary("Show hour by hour"),
                               html.P("CAMS hour by hour (line) and its daily means (dotted); our daily forecast in orange. "
                                      "Below: the mixing-layer height.", className="note"),
                               dcc.Graph(figure=outlook_figure(latest), config=GRAPH, style={"height": "360px"})],
                              className="hourly")),
            html.Div(className="toolbar", children=[
                html.H2("How good is it?"), html.Div(className="spacer"),
                html.Div(className="station-picker", children=[
                    html.Span("Station", className="note"),
                    dcc.RadioItems(id="station", options=[{"label": s, "value": s} for s in stations], value=stations[0],
                                   className="pills", inline=True)]),
            ]),
            card(title("Forecast vs reality, 2026", "Backtest: each day forecast from what was known the morning before, weather forecast included. Hover to compare."),
                 dcc.Graph(id="backtest", config=GRAPH, style={"height": "360px"}),
                 html.Details([html.Summary("Show the data as a table"), html.Div(id="backtest-table", className="scroll")])),
            html.Div(className="grid two", children=[
                card(title("Which model wins", "Chronos-2, a pretrained deep network, is the most accurate once it gets the weather. But it needs recent measurements."),
                     dcc.Graph(id="models", config=GRAPH, style={"height": "360px"}),
                     html.P(id="lag-text", className="note callout")),
                card(title("What drives our forecast", "Permutation importance on the 2026 test year: how much worse the forecast gets when an input is scrambled."),
                     dcc.Graph(id="drivers", config=GRAPH, style={"height": "360px"})),
            ]),
            html.Div(className="grid two", children=[
                card(title("Four years of daily PM2.5", "Every measured day since 2023; blank means no measurement. Winters are where the bad days are."),
                     dcc.Graph(id="calendar", config=GRAPH, style={"height": "300px"})),
                card(title("Low mixing layer, dirty air", html.Span(id="rho-text")), dcc.Graph(id="mixing", config=GRAPH, style={"height": "300px"})),
            ]),
            html.H2("How it works", style={"margin": "26px 2px 12px", "fontSize": "21px"}),
            how_it_works(),
            card(title("Forecast log", f"Every published forecast. {n_scored} scored so far: the EEA publishes measurements "
                       "about three weeks late, so the first scores arrive in early January."),
                 log_table(hist), *recent_check(bt)),
            html.Footer([
                html.Div("Measurements: European Environment Agency (2026 data unverified) · Air-quality model: Copernicus "
                         "Atmosphere Monitoring Service, via Open-Meteo · Weather: Open-Meteo (CC BY 4.0) · Low-cost sensors: "
                         "Sensor.Community (ODbL)"),
            ]),
        ]),
        dcc.Interval(id="tick", interval=5 * 60 * 1000),
        # two early checks, so a page opened right after the server wakes picks up the live sensors within a minute
        dcc.Interval(id="tick-soon", interval=20 * 1000, max_intervals=2),
        dcc.Store(id="sensor-snapshot", data=(latest or {}).get("sensors", [])),
    ])


# ---------------------------------------------------------------- app and callbacks
app = Dash(__name__, title="Cluj-Napoca Air", update_title=None)
server = app.server
app.layout = serve_layout


@app.callback(Output("map", "figure"), Output("live-chip", "children"), Output("map-sub", "children"),
              Input("tick", "n_intervals"), Input("tick-soon", "n_intervals"), State("sensor-snapshot", "data"))
def refresh_map(_, __, snapshot):
    sensors, is_live = live_sensors(snapshot)
    summary = summarize_sensors(sensors)
    if not summary:
        return map_figure([]), "Sensors unavailable", "Live sensor data is unavailable right now."
    when = summary["timestamp_utc"][11:16]
    chip = (f"{summary['n_sensors']} sensors live · median {summary['pm25_median']:.1f} µg/m³" if is_live
            else f"Sensor snapshot from {when} UTC")
    sub = (f"{summary['n_sensors']} low-cost sensors, {when} UTC. Uncorrected: they read high in humid air. "
           "The box is the model grid cell all our inputs come from.")
    return map_figure(sensors, live=is_live), chip, sub


@app.callback(Output("backtest", "figure"), Output("backtest-table", "children"), Output("models", "figure"),
              Output("drivers", "figure"), Output("calendar", "figure"), Output("mixing", "figure"), Output("rho-text", "children"),
              Output("lag-text", "children"), Input("station", "value"))
def station_views(st):
    bt = load("backtest_PM25.json")
    s = bt["series"][st]
    fmt = lambda v: "–" if v is None else f"{v:.1f}"
    table = html.Table([html.Thead(html.Tr([html.Th("Date", className="l"), html.Th("Measured"), html.Th("Our model"), html.Th("CAMS")])),
                        html.Tbody([html.Tr([html.Td(d, className="l"), html.Td(fmt(o)), html.Td(fmt(m)), html.Td(fmt(c))])
                                    for d, o, m, c in zip(s["dates"], s["observed"], s["gbm_mos"], s["cams"])])])
    mix, rho = mixing_figure(bt["daily"], st)
    rho_text = (f"Each dot is a day at {st}. The lower the mixing layer, the higher the PM2.5 "
                f"(rank correlation {rho:.2f}).".replace("-", "−", 1) if rho < 0 else
                f"Each dot is a day at {st}. Rank correlation with the mixing layer: {rho:.2f}.")
    return (backtest_figure(s), table, models_figure(bt["summary"]["stations"][st]),
            drivers_figure(bt["importance"][st]["gbm_mos"]), calendar_figure(bt["daily"], st), mix, rho_text, lag_text(st))


def lag_text(st: str) -> str:
    """One sentence from the three-week check (aq/lag_check.py), if it has been run."""
    lag = load("lag_check_PM25.json")
    if not lag or st not in lag["stations"]:
        return ""
    parts = []
    for fold, r in lag["stations"][st].items():
        year = fold.replace("test ", "")[:4]
        parts.append(f"{year}: {r['chronos_weather_lag21']['mae']:.2f} against {r['gbm_mos']['mae']:.2f} for our model "
                     f"and {r['cams']['mae']:.2f} for CAMS")
    return ("Can it run live? The EEA data arrive about three weeks late. With three-week-old measurements, "
            "Chronos-2 + weather scores " + "; ".join(parts) + ". (Scored on every measured day, so our model's "
            "numbers differ slightly from the bars.)")


if __name__ == "__main__":
    app.run(debug=False, port=int(os.environ.get("PORT", 8050)))
