from datetime import datetime, timezone
import requests
from src.config import AQICN_TOKEN, CITY_NAME, LAT, LON, OPENWEATHER_API_KEY

def test_openweather(lat: float, lon: float, api_key: str | None) -> dict:
    if not api_key:
        return {"source": "openweather", "status": "missing_key"}

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}
    resp = requests.get(url, params=params, timeout=15)

    if resp.status_code == 401:
        return {
            "source": "openweather",
            "status": "pending_activation",
            "detail": "Key valid format mein hai, lekin OpenWeather server par abhi activate nahi hui.",
        }

    resp.raise_for_status()
    data = resp.json()
    return {
        "source": "openweather",
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "city": data.get("name"),
        "temperature_c": data.get("main", {}).get("temp"),
        "humidity_pct": data.get("main", {}).get("humidity"),
        "wind_speed_ms": data.get("wind", {}).get("speed"),
    }

def test_aqicn(city: str, lat: float, lon: float, token: str | None) -> dict:
    if not token:
        return {"source": "aqicn", "status": "missing_token"}

    url = f"https://api.waqi.info/feed/geo:{lat};{lon}/"
    resp = requests.get(url, params={"token": token}, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("status") != "ok":
        return {"source": "aqicn", "status": "error", "detail": payload}

    d = payload["data"]
    return {
        "source": "aqicn",
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "station": d.get("city", {}).get("name"),
        "aqi": d.get("aqi"),
    }

if __name__ == "__main__":
    print(f"Testing APIs for {CITY_NAME} ({LAT}, {LON})...\n")
    print("OpenWeather ->", test_openweather(LAT, LON, OPENWEATHER_API_KEY))
    print("AQICN       ->", test_aqicn(CITY_NAME, LAT, LON, AQICN_TOKEN))
