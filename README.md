# 🌤️ AgentWeather — Autonomous 24-Hour Weather & AQI Forecasting System

An end-to-end, automated **multi-agent machine learning pipeline** that forecasts 24-hour weather and air quality metrics for **Karachi, Pakistan** (`24.8607° N, 67.0011° E`), monitors data/prediction drift, generates threshold-based safety alerts and structured reports, and serves live results through a modern **Streamlit dashboard** — orchestrated by **LangGraph** and scheduled via **GitHub Actions**.

---

## 📌 Key Highlights

- **Location:** Karachi, Pakistan (displayed in PKT / `Asia/Karachi`, stored internally in UTC)
- **7 Hourly Targets (Next 24 Hours):**
  1. `temperature_2m` (°C)
  2. `relative_humidity_2m` (%)
  3. `precipitation` (mm)
  4. `wind_speed_10m` (km/h)
  5. `wind_direction_10m` (°)
  6. `uv_index`
  7. `us_aqi` (US Air Quality Index)
- **4-Agent LangGraph Workflow:** Modular agents (`forecast_agent`, `alert_agent`, `report_agent`, `drift_agent`) with deterministic local fallbacks when external API keys (Hopsworks / Groq) are absent.
- **Automated MLOps:** Scheduled `daily.yml` and `hourly.yml` GitHub Actions workflows run the full pipeline and automatically commit updated `models/` and `reports/` back to `main`.
- **Interactive Web Dashboard:** Dark-themed Streamlit app (`app.py`) featuring a hero forecast card, KPI stats, paginated hourly carousel, interactive Altair gradient area charts, alerts, EDA, model comparison, and live JSON/drift logs.

---

## 🏗️ System Architecture

```text
Open-Meteo Weather & AQI Data
          │
          ▼
[ Data Collection & Preprocessing ]  ──► data/processed_hourly.csv
          │
          ▼
[ Model Selection & Registry ]       ──► models/ + reports/best_models.csv
          │
          ▼
┌──────────────────────────────────────────────────────────────────┐
│            4-Agent LangGraph Workflow (graph_workflow.py)        │
│                                                                  │
│  1. forecast_agent ──► Recursive 24h forecast (forecast_24h.json)│
│  2. alert_agent    ──► Group alerts (alerts_24h.json)            │
│  3. report_agent   ──► Markdown & JSON report (weather_report_24h│
│  4. drift_agent    ──► PSI / drift check (drift_report.json)     │
└──────────────────────────────────────────────────────────────────┘
          │
          ├──► Streamlit Dashboard (app.py)
          └──► GitHub Actions (daily.yml & hourly.yml auto-commits)
