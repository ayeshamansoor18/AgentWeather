from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
from src.config import AQICN_TOKEN, CITY_NAME, LAT, LON


def fetch_hourly_weather(lat: float, lon: float, days: int = 7) -> pd.DataFrame:
    """Fetch past N days of hourly weather from Open-Meteo."""
    end_date = (datetime.now(timezone.utc) - timedelta(days=1)).date()
    start_date = end_date - timedelta(days=days)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m",
            "wind_direction_10m",
            "uv_index",
        ],
        "timezone": "UTC",
    }
    res = requests.get(url, params=params, timeout=20)
    res.raise_for_status()

    df = pd.DataFrame(res.json()["hourly"])
    df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
    return df.drop(columns=["time"])


def fetch_hourly_aqi(lat: float, lon: float, days: int = 7) -> pd.DataFrame:
    """Fetch past N days of hourly US AQI from Open-Meteo."""
    end_date = (datetime.now(timezone.utc) - timedelta(days=1)).date()
    start_date = end_date - timedelta(days=days)

    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ["us_aqi", "pm2_5", "pm10"],
        "timezone": "UTC",
    }
    res = requests.get(url, params=params, timeout=20)
    res.raise_for_status()

    df = pd.DataFrame(res.json()["hourly"])
    df["timestamp_utc"] = pd.to_datetime(df["time"], utc=True)
    return df.drop(columns=["time"])


def fetch_current_aqicn(lat: float, lon: float, token: str | None) -> dict:
    """Fetch current AQI reading from AQICN."""
    if not token:
        return {"status": "missing_token"}

    url = f"https://api.waqi.info/feed/geo:{lat};{lon}/"
    res = requests.get(url, params={"token": token}, timeout=15)
    res.raise_for_status()
    data = res.json()

    if data.get("status") != "ok":
        return {"status": "error", "detail": data}

    return {
        "status": "ok",
        "station": data["data"].get("city", {}).get("name"),
        "aqi": data["data"].get("aqi"),
    }


if __name__ == "__main__":
    print(f"Collecting data for {CITY_NAME} ({LAT}, {LON})...")

    weather_df = fetch_hourly_weather(LAT, LON, days=7)
    aqi_df = fetch_hourly_aqi(LAT, LON, days=7)

    df = pd.merge(weather_df, aqi_df, on="timestamp_utc", how="inner").sort_values("timestamp_utc")
    df.to_csv("data/raw_hourly.csv", index=False)

    current_aqi = fetch_current_aqicn(LAT, LON, AQICN_TOKEN)

    print("Saved rows:", len(df))
    print("From:", df["timestamp_utc"].min(), "To:", df["timestamp_utc"].max())
    print("Current AQICN:", current_aqi)
