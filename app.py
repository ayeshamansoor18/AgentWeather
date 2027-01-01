import html
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPORTS = Path("reports")
DATA = Path("data")
CITY = "Karachi"
TZ = "Asia/Karachi"

FORECAST_FILE = REPORTS / "forecast_24h.json"
ALERTS_FILE = REPORTS / "alerts_24h.json"
MODELS_FILE = REPORTS / "best_models.csv"
RAW_FILE = DATA / "processed_hourly.csv"

TIME_COLS = ["target_time", "timestamp", "ts", "time", "datetime", "date"]
HIDDEN_COLS = {"hour_ahead", "horizon", "step", "lead_hour"}
LABELS = {
    "temperature_2m": "Temperature (°C)",
    "us_aqi": "Air quality (US AQI)",
    "apparent_temperature": "Feels like (°C)",
    "relative_humidity_2m": "Humidity (%)",
    "wind_speed_10m": "Wind (km/h)",
    "precipitation": "Precipitation (mm)",
}

st.set_page_config(page_title="AgentWeather", page_icon="🌤️", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=DM+Sans:opsz,wght@9..40,400;9..40,600&display=swap');
.stApp {background:#04022b; color:#fff;}
.stApp, .stApp p, .stApp label, .stApp button, .stApp input {font-family:'DM Sans',sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .big {font-family:'Bricolage Grotesque',sans-serif !important;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1180px; padding-top:3rem;}
.brand {font-weight:600; font-size:1.05rem;}
.title {text-align:center; font-size:clamp(2rem,5vw,3.3rem); font-weight:800; margin:1.5rem 0 2rem;}
.stTabs [data-baseweb="tab-list"] {justify-content:center; gap:8px; flex-wrap:wrap;}
.stTabs [data-baseweb="tab"] {background:#1c1b48; border-radius:10px; padding:6px 18px; height:auto;}
.stTabs [aria-selected="true"] {background:#4455da; color:#fff;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
.hero {background:linear-gradient(120deg,#5667f0,#2a2178); border-radius:22px; padding:2.5rem 2rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem; min-height:230px;}
.hero h2 {margin:0; padding:0; color:#fff;}
.hero .big {font-size:clamp(3.5rem,9vw,6rem); font-weight:800;}
.grid {display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:14px; margin:14px 0 26px;}
.card {background:#1c1b48; border:1px solid #33326a; border-radius:14px; padding:16px;}
.card small {display:block; color:#c9c8e8;}
.card b {display:block; font-size:1.8rem; font-weight:400; margin-top:8px;}
.hour {text-align:center; padding:14px 6px;}
.hour .ico {font-size:2rem; margin:8px 0;}
.stButton button {background:#25253f; color:#fff; border:1px solid #4455da; border-radius:10px;}
.stButton button:hover {background:#4455da; color:#fff;}
div[data-baseweb="select"] > div {background:#1c1b48; border-color:#33326a; color:#fff;}
</style>""", unsafe_allow_html=True)


def find_col(df, key):
    """Exact column name first, then a prefixed/suffixed version (e.g. temperature_2m_pred)."""
    if key in df.columns:
        return key
    return next((c for c in df.columns if key in c and "lower" not in c and "upper" not in c), None)


def to_local(series):
    """Source timestamps are UTC; show them in Karachi time."""
    return pd.to_datetime(series, utc=True).dt.tz_convert(TZ).dt.tz_localize(None)


def load_forecast():
    data = json.loads(FORECAST_FILE.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)), data)
    df = pd.json_normalize(data)
    if df.empty:
        st.warning("forecast_24h.json is empty. Run the pipeline again.")
        st.stop()
    time_col = next((c for c in TIME_COLS if c in df.columns), df.columns[0])
    df[time_col] = to_local(df[time_col])
    # Long format (one row per variable) -> one column per variable
    var = next((c for c in ["target", "variable", "metric"] if c in df.columns), None)
    val = next((c for c in ["prediction", "forecast", "value", "yhat"] if c in df.columns), None)
    if var and val:
        df = df.pivot_table(index=time_col, columns=var, values=val).reset_index()
    df.columns = [c.replace("forecasts.", "") for c in df.columns]
    return df.sort_values(time_col).reset_index(drop=True), time_col


def load_raw():
    if not RAW_FILE.exists():
        return None, None
    df = pd.read_csv(RAW_FILE)
    ts = next((c for c in TIME_COLS if c in df.columns), None)
    if ts:
        df[ts] = to_local(df[ts])
        df = df.sort_values(ts)
    return df, ts


def weather_icon(row, when):
    rain = row.get(find_col(fc, "precipitation"))
    cloud = row.get(find_col(fc, "cloud_cover"))
    if pd.notna(rain) and rain > 0.1:
        return "🌧️"
    if pd.notna(cloud):
        if cloud > 60:
            return "☁️"
        return "☀️" if 6 <= when.hour < 19 else "🌙"
    return "🌤️"


def aqi_label(v):
    for limit, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                        (200, "Unhealthy"), (300, "Very unhealthy")]:
        if v <= limit:
            return name
    return "Hazardous"


def current_value(key):
    """Next forecast hour if available, else the last observed reading."""
    col = find_col(fc, key)
    if col and pd.notna(fc[col].iloc[0]):
        return fc[col].iloc[0], "forecast"
    if raw is not None and key in raw.columns and raw[key].notna().any():
        return raw[key].dropna().iloc[-1], "last observed"
    return None, ""


def area_chart(df, x, y, title, color="#7c8cff"):
    d = df[[x, y]].dropna().copy()
    if d.empty:
        st.info(f"No data for {title}.")
        return
    # Altair fix: rename columns to avoid dot (.) issues from json_normalize
    d.columns = ["_x", "_y"]
    pad = max((d["_y"].max() - d["_y"].min()) * 0.15, 1)
    chart = (
        alt.Chart(d)
        .mark_area(
            interpolate="monotone", clip=True, line={"color": color, "strokeWidth": 3},
            color=alt.Gradient(
                gradient="linear", x1=0, x2=0, y1=0, y2=1,
                stops=[alt.GradientStop(color="#04022b", offset=1), alt.GradientStop(color=color, offset=0)],
            ),
            opacity=0.75,
        )
        .encode(
            x=alt.X("_x:T", title=None),
            y=alt.Y("_y:Q", title=title, scale=alt.Scale(domain=[d["_y"].min() - pad, d["_y"].max() + pad])),
            tooltip=[alt.Tooltip("_x:T", title="Time", format="%d %b, %I %p"),
                     alt.Tooltip("_y:Q", title=title, format=".1f")],
        )
        .properties(height=320, background="transparent")
        .configure_axis(labelColor="#c9c8e8", titleColor="#c9c8e8", gridColor="#25253f")
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True, theme=None)


def stat_cards(items):
    cards = "".join(f'<div class="card"><small>{a}</small><b>{b}</b><small>{c}</small></div>' for a, b, c in items)
    st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)


def hourly_carousel(time_col, temp_col, per_page=6):
    pages = max((len(fc) - 1) // per_page + 1, 1)
    page = st.session_state.get("page", 0) % pages
    left, mid, right = st.columns([6, 1, 1])
    left.subheader("Hourly forecast")
    if mid.button("‹", key="prev", use_container_width=True):
        page = (page - 1) % pages
    if right.button("›", key="next", use_container_width=True):
        page = (page + 1) % pages
    st.session_state.page = page

    cards = ""
    for _, r in fc.iloc[page * per_page:(page + 1) * per_page].iterrows():
        temp = f"{r[temp_col]:.0f}°" if temp_col and pd.notna(r[temp_col]) else "–"
        cards += (f'<div class="card hour">{r[time_col]:%I %p}'
                  f'<div class="ico">{weather_icon(r, r[time_col])}</div><strong>{temp}</strong></div>')
    st.markdown(f'<div class="grid" style="grid-template-columns:repeat({per_page},minmax(60px,1fr));'
                f'overflow-x:auto">{cards}</div>', unsafe_allow_html=True)
    st.caption(f"Page {page + 1} of {pages}")


st.markdown('<div class="brand">🌤️ AgentWeather</div>', unsafe_allow_html=True)
st.markdown(f'<div class="title big">How’s the sky over {CITY} today?</div>', unsafe_allow_html=True)

if not FORECAST_FILE.exists():
    st.warning("Run the pipeline first: python src/agents/graph_workflow.py")
    st.stop()

fc, time_col = load_forecast()
raw, ts_col = load_raw()
temp_col = find_col(fc, "temperature_2m")
metrics = [c for c in fc.columns
           if c != time_col and c not in HIDDEN_COLS and pd.api.types.is_numeric_dtype(fc[c])]

tabs = st.tabs(["Forecast", "Agent activity", "EDA", "Models", "Drift and logs"])

with tabs[0]:
    temp, source = current_value("temperature_2m")
    big = f"{temp:.0f}°" if temp is not None else "–"
    first = fc.iloc[0]
    st.markdown(
        f'<div class="hero"><div><h2>{CITY}, Pakistan</h2>{first[time_col]:%A, %d %b, %I %p} PKT'
        f'<br>Temperature: {source or "not available"}</div>'
        f'<div class="big">{weather_icon(first, first[time_col])} {big}</div></div>',
        unsafe_allow_html=True,
    )

    items = []
    for key, label, unit in [("apparent_temperature", "Feels like", "°"), ("relative_humidity_2m", "Humidity", "%"),
                             ("wind_speed_10m", "Wind", " km/h"), ("precipitation", "Precipitation", " mm"),
                             ("us_aqi", "US AQI", "")]:
        v, src = current_value(key)
        if v is not None:
            note = f"{aqi_label(v)}, {src}" if key == "us_aqi" else src
            items.append((label, f"{v:.0f}{unit}", note))
    if items:
        stat_cards(items)

    hourly_carousel(time_col, temp_col)

    st.subheader("24-hour trend")
    if metrics:
        default = metrics.index(temp_col) if temp_col in metrics else 0
        metric = st.selectbox("Choose a metric", metrics, index=default, format_func=lambda c: LABELS.get(c, c))
        area_chart(fc, time_col, metric, LABELS.get(metric, metric),
                   "#ffb547" if "aqi" in metric else "#7c8cff")
    else:
        st.info("No numeric forecast columns found.")

    report_md = next(iter(REPORTS.glob("*report*.md")), None)
    if report_md:
        with st.expander("Read the full forecast report"):
            st.markdown(report_md.read_text(encoding="utf-8"))

with tabs[1]:
    st.subheader("Alerts")
    if ALERTS_FILE.exists():
        al = json.loads(ALERTS_FILE.read_text(encoding="utf-8"))
        if isinstance(al, dict):
            al = al.get("alerts", [al])
        if al:
            for a in al:
                if isinstance(a, dict):
                    body = "".join(f"<div><small>{html.escape(str(k))}: {html.escape(str(v))}</small></div>"
                                   for k, v in a.items())
                else:
                    body = html.escape(str(a))
                st.markdown(f'<div class="card" style="margin-bottom:10px">⚠️ {body}</div>', unsafe_allow_html=True)
        else:
            st.success("No alerts for the next 24 hours.")
    else:
        st.info("No alerts file found yet.")

with tabs[2]:
    if raw is not None:
        num_cols = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])]
        if num_cols:
            m = st.selectbox("Metric", num_cols, format_func=lambda c: LABELS.get(c, c))
            s = raw[m]
            stat_cards([("Mean", f"{s.mean():.2f}", ""), ("Min", f"{s.min():.2f}", ""),
                        ("Max", f"{s.max():.2f}", ""), ("Missing", f"{s.isna().sum()}", "values")])
            if ts_col:
                area_chart(raw.tail(24 * 30), ts_col, m, LABELS.get(m, m))
                st.caption("Last 720 rows, Karachi time")
            else:
                st.line_chart(s)
            with st.expander("Missing values and correlation"):
                st.dataframe(raw.isna().sum().rename("missing"), use_container_width=True)
                st.dataframe(raw[num_cols].corr().round(2), use_container_width=True)
        else:
            st.info("No numeric columns in the data.")
    else:
        st.info(f"{RAW_FILE} not found.")

with tabs[3]:
    if MODELS_FILE.exists():
        st.subheader("Best models")
        st.dataframe(pd.read_csv(MODELS_FILE), use_container_width=True, hide_index=True)
    else:
        st.info(f"{MODELS_FILE} not found.")

with tabs[4]:
    st.subheader("Execution and drift logs")
    log_files = sorted({f for p in ["*log*.json", "*log*.csv", "*drift*"] for f in REPORTS.glob(p) if f.is_file()})
    if not log_files:
        st.info("No drift or execution logs found in reports/.")
    for lf in log_files:
        with st.expander(lf.name):
            if lf.suffix == ".csv":
                st.dataframe(pd.read_csv(lf), use_container_width=True)
            elif lf.suffix == ".json":
                st.json(json.loads(lf.read_text(encoding="utf-8")))
            elif lf.suffix in {".png", ".jpg", ".jpeg"}:
                st.image(str(lf))
            else:
                st.text(lf.read_text(encoding="utf-8", errors="replace"))