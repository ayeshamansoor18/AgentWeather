import os
from dotenv import load_dotenv

load_dotenv()

def _clean_env(key: str, default: str | None = None) -> str | None:
    val = os.getenv(key)
    if val is not None and str(val).strip() != "":
        return str(val).strip()
    return default

CITY_NAME: str = _clean_env("CITY_NAME", "Karachi") or "Karachi"
LAT: float = float(_clean_env("LAT", "24.8607") or "24.8607")
LON: float = float(_clean_env("LON", "67.0011") or "67.0011")

OPENWEATHER_API_KEY: str | None = _clean_env("OPENWEATHER_API_KEY")
AQICN_TOKEN: str | None = _clean_env("AQICN_TOKEN")
