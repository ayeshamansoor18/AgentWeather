from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FORECAST_PATH = ROOT / "reports" / "forecast_24h.json"
OUT_PATH = ROOT / "reports" / "alerts_24h.json"

THRESHOLDS = {
    "aqi_moderate": 100.0,
    "aqi_unhealthy_sensitive": 150.0,
    "aqi_unhealthy": 200.0,
    "temp_heat_worker": 35.0,
    "temp_extreme_worker": 40.0,
    "uv_high": 7.0,
    "wind_gust_worker": 35.0,
    "precip_heavy_mm": 5.0,
    "humidity_muggy": 80.0,
}


def _evaluate_hour(rec: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    f = rec.get("forecasts", {})
    ts = rec.get("timestamp", "")
    hour = rec.get("hour_ahead")

    aqi = float(f.get("us_aqi", 0.0))
    temp = float(f.get("temperature_2m", 0.0))
    uv = float(f.get("uv_index", 0.0))
    wind = float(f.get("wind_speed_10m", 0.0))
    precip = float(f.get("precipitation", 0.0))
    rh = float(f.get("relative_humidity_2m", 0.0))

    groups: dict[str, list[dict[str, Any]]] = {
        "general_public": [],
        "sensitive_groups": [],
        "outdoor_workers": [],
    }

    def add(grp: str, level: str, metric: str, value: float, msg: str) -> None:
        groups[grp].append({
            "hour_ahead": hour,
            "timestamp": ts,
            "level": level,
            "metric": metric,
            "value": value,
            "message": msg,
        })

    if aqi >= THRESHOLDS["aqi_unhealthy"]:
        add("general_public", "HIGH", "us_aqi", aqi, "Unhealthy AQI; limit outdoor activity.")
        add("sensitive_groups", "CRITICAL", "us_aqi", aqi, "Avoid outdoor exposure; wear N95.")
        add("outdoor_workers", "HIGH", "us_aqi", aqi, "Mandatory breaks and N95/respirator.")
    elif aqi >= THRESHOLDS["aqi_unhealthy_sensitive"]:
        add("sensitive_groups", "HIGH", "us_aqi", aqi, "Unhealthy for sensitive groups; stay indoors.")
        add("outdoor_workers", "MODERATE", "us_aqi", aqi, "Monitor symptoms; shorten heavy shifts.")
    elif aqi >= THRESHOLDS["aqi_moderate"]:
        add("sensitive_groups", "MODERATE", "us_aqi", aqi, "Moderate AQI; watch respiratory symptoms.")

    if temp >= THRESHOLDS["temp_extreme_worker"]:
        add("general_public", "HIGH", "temperature_2m", temp, "Extreme heat; avoid midday travel.")
        add("sensitive_groups", "CRITICAL", "temperature_2m", temp, "Heatstroke risk; stay in cool space.")
        add("outdoor_workers", "CRITICAL", "temperature_2m", temp, "Stop heavy outdoor work; hydrate.")
    elif temp >= THRESHOLDS["temp_heat_worker"]:
        add("outdoor_workers", "HIGH", "temperature_2m", temp, "High heat; shaded rest & water every 30m.")
        add("sensitive_groups", "MODERATE", "temperature_2m", temp, "Limit sun exposure.")

    if uv >= THRESHOLDS["uv_high"]:
        add("general_public", "MODERATE", "uv_index", uv, "High UV; use sunscreen/sunglasses.")
        add("outdoor_workers", "HIGH", "uv_index", uv, "High UV; hat, sleeves, UV protection.")

    if wind >= THRESHOLDS["wind_gust_worker"]:
        add("general_public", "MODERATE", "wind_speed_10m", wind, "Strong winds/dust possible.")
        add("outdoor_workers", "HIGH", "wind_speed_10m", wind, "High wind hazard; secure gear/scaffolding.")

    if precip >= THRESHOLDS["precip_heavy_mm"]:
        add("general_public", "HIGH", "precipitation", precip, "Heavy rain; waterlogging/commute delay.")
        add("outdoor_workers", "HIGH", "precipitation", precip, "Slip/electrical hazard; pause exposed work.")

    if rh >= THRESHOLDS["humidity_muggy"] and temp >= 30.0:
        add("outdoor_workers", "MODERATE", "relative_humidity_2m", rh, "High heat-humidity stress.")

    return groups


def _send_webhook_if_configured(payload: dict[str, Any]) -> str:
    url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if not url:
        return "skipped_no_webhook"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return f"sent_http_{resp.status}"
    except Exception as exc:
        return f"failed:{exc}"


def main() -> None:
    if not FORECAST_PATH.exists():
        raise FileNotFoundError(f"Missing {FORECAST_PATH}")

    forecast = json.loads(FORECAST_PATH.read_text(encoding="utf-8"))
    series = forecast.get("series", [])

    by_group: dict[str, list[dict[str, Any]]] = {
        "general_public": [],
        "sensitive_groups": [],
        "outdoor_workers": [],
    }
    for rec in series:
        evaluated = _evaluate_hour(rec)
        for grp, items in evaluated.items():
            by_group[grp].extend(items)

    summary = {
        grp: {
            "total_alerts": len(items),
            "critical": sum(1 for a in items if a["level"] == "CRITICAL"),
            "high": sum(1 for a in items if a["level"] == "HIGH"),
            "moderate": sum(1 for a in items if a["level"] == "MODERATE"),
        }
        for grp, items in by_group.items()
    }

    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "city": forecast.get("city", "Karachi"),
        "source_forecast": str(FORECAST_PATH.relative_to(ROOT)),
        "thresholds": THRESHOLDS,
        "summary": summary,
        "alerts": by_group,
    }

    delivery_status = _send_webhook_if_configured(output)
    output["notification_status"] = delivery_status

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved alerts -> {OUT_PATH} | webhook: {delivery_status}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()