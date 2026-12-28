from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FORECAST_PATH = ROOT / "reports" / "forecast_24h.json"
ALERTS_PATH = ROOT / "reports" / "alerts_24h.json"
OUT_MD = ROOT / "reports" / "weather_report_24h.md"
OUT_JSON = ROOT / "reports" / "weather_report_24h.json"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def _compute_stats(series: list[dict[str, Any]]) -> dict[str, Any]:
    def col(name: str) -> list[float]:
        return [float(r.get("forecasts", {}).get(name, 0.0)) for r in series]

    temps = col("temperature_2m")
    aqis = col("us_aqi")
    hum = col("relative_humidity_2m")
    wind = col("wind_speed_10m")
    rain = col("precipitation")
    uv = col("uv_index")

    return {
        "temp_min": round(min(temps), 1) if temps else 0.0,
        "temp_max": round(max(temps), 1) if temps else 0.0,
        "aqi_min": round(min(aqis), 1) if aqis else 0.0,
        "aqi_max": round(max(aqis), 1) if aqis else 0.0,
        "aqi_avg": round(sum(aqis) / len(aqis), 1) if aqis else 0.0,
        "humidity_avg": round(sum(hum) / len(hum), 1) if hum else 0.0,
        "wind_max": round(max(wind), 1) if wind else 0.0,
        "precip_total": round(sum(rain), 2) if rain else 0.0,
        "uv_max": round(max(uv), 1) if uv else 0.0,
    }


def _fallback_report(city: str, stats: dict[str, Any], alert_summary: dict[str, Any]) -> str:
    gp = alert_summary.get("general_public", {}).get("total_alerts", 0)
    sg = alert_summary.get("sensitive_groups", {}).get("total_alerts", 0)
    ow = alert_summary.get("outdoor_workers", {}).get("total_alerts", 0)

    return "\n".join([
        f"# 24-Hour Weather & AQI Report — {city}",
        "",
        "## Overview",
        f"- **Temperature:** {stats['temp_min']}°C to {stats['temp_max']}°C",
        f"- **US AQI:** avg {stats['aqi_avg']} (range {stats['aqi_min']}–{stats['aqi_max']})",
        f"- **Humidity (avg):** {stats['humidity_avg']}%",
        f"- **Wind (max):** {stats['wind_max']} km/h",
        f"- **Total Precipitation:** {stats['precip_total']} mm",
        f"- **Peak UV Index:** {stats['uv_max']}",
        "",
        "## Alerts Summary",
        f"- **General Public:** {gp} alerts",
        f"- **Sensitive Groups:** {sg} alerts",
        f"- **Outdoor Workers:** {ow} alerts",
        "",
        "## Recommendations",
        "- Sensitive groups (asthma, elderly, children) should monitor air quality and limit prolonged outdoor exertion if symptoms appear."
        if sg > 0
        else "- Air quality is within comfortable limits for most groups.",
        "- Outdoor workers should stay hydrated and take regular shade breaks during peak hours."
        if ow > 0 or stats["temp_max"] >= 35
        else "- No severe heat/wind advisories active for outdoor work.",
        "- Carry a mask if commuting through congested areas during higher AQI hours.",
    ])


def _try_groq_report(city: str, stats: dict[str, Any], alert_summary: dict[str, Any]) -> tuple[str | None, str]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None, "fallback_no_groq_key"

    prompt = (
        f"Write a concise, clear 24-hour weather and air quality summary report in Markdown for {city}. "
        f"Include Overview, Alerts Summary, and practical Recommendations for general public, sensitive groups, "
        f"and outdoor workers. Use only these verified stats:\n"
        f"Stats: {json.dumps(stats)}\n"
        f"Alert Summary: {json.dumps(alert_summary)}"
    )

    body = {
        "model": GROQ_MODEL,
        "messages": [
            {"role": "system", "content": "You are a concise meteorology and air-quality briefing assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 500,
    }

    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            return text, f"groq_ok:{GROQ_MODEL}"
    except Exception as exc:
        return None, f"fallback_groq_error:{exc}"


def main() -> None:
    if not FORECAST_PATH.exists():
        raise FileNotFoundError(f"Missing {FORECAST_PATH}")
    if not ALERTS_PATH.exists():
        raise FileNotFoundError(f"Missing {ALERTS_PATH}")

    forecast = json.loads(FORECAST_PATH.read_text(encoding="utf-8"))
    alerts = json.loads(ALERTS_PATH.read_text(encoding="utf-8"))

    city = forecast.get("city", "Karachi")
    series = forecast.get("series", [])
    stats = _compute_stats(series)
    alert_summary = alerts.get("summary", {})

    report_md, source_status = _try_groq_report(city, stats, alert_summary)
    if not report_md:
        report_md = _fallback_report(city, stats, alert_summary)

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(report_md + "\n", encoding="utf-8")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "city": city,
        "generator": source_status,
        "stats": stats,
        "alert_summary": alert_summary,
        "report_file": str(OUT_MD.relative_to(ROOT)),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved report -> {OUT_MD} | mode: {source_status}")
    print(f"Saved metadata -> {OUT_JSON}")


if __name__ == "__main__":
    main()