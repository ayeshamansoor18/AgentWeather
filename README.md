# AgentWeather
Agentic AI Weather & AQI Forecasting System for 24-hour predictions, alerts, and weather reports.

## Progress

### Day 1 — Setup & API Tests
- Created project folders (`src/`, `notebooks/`, `dashboard/`, `models/`, `logs/`, `.github/workflows/`, `reports/`).
- Added `.gitignore`, `requirements.txt`, `src/config.py`, and `src/api_test.py`.
- Tested OpenWeather and AQICN APIs.

### Day 2 — Data Collection (`day2-data-collection`)
- Created branch `day2-data-collection`.
- Added `src/collect_data.py` to fetch hourly historical weather and AQI data via Open-Meteo and check current AQICN readings.

## How to Run in Colab
1. Add `CITY_NAME`, `LAT`, `LON`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, and `GITHUB_TOKEN` in Colab Secrets.
2. Clone the repo, install `requirements.txt`, and run:
   - `python -m src.api_test`
   - `python -m src.collect_data`
