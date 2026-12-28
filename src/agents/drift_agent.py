from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed_hourly.csv"
FORECAST_PATH = ROOT / "reports" / "forecast_24h.json"
OUT_PATH = ROOT / "reports" / "drift_report.json"

TARGETS = [
    "precipitation",
    "relative_humidity_2m",
    "temperature_2m",
    "us_aqi",
    "uv_index",
    "wind_direction_10m",
    "wind_speed_10m",
]


def _psi(expected: np.ndarray, actual: np.ndarray, bins: int = 8) -> float:
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 10 or len(actual) < 5:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_hist, _ = np.histogram(expected, bins=edges)
    act_hist, _ = np.histogram(actual, bins=edges)
    eps = 1e-6
    exp_p = np.clip(exp_hist / max(len(expected), 1), eps, None)
    act_p = np.clip(act_hist / max(len(actual), 1), eps, None)
    return float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))


def run_drift_check(
    data_path: Path = DATA_PATH,
    forecast_path: Path = FORECAST_PATH,
    out_path: Path = OUT_PATH,
) -> dict[str, Any]:
    if not data_path.exists():
        raise FileNotFoundError(f"Missing {data_path}")
    if not forecast_path.exists():
        raise FileNotFoundError(f"Missing {forecast_path}")

    df = pd.read_csv(data_path)
    forecast = json.loads(forecast_path.read_text(encoding="utf-8"))
    series = forecast.get("series", [])

    per_target: dict[str, dict[str, Any]] = {}
    statuses: list[str] = []

    for t in TARGETS:
        ref = pd.to_numeric(df.get(t, pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
        cur = np.array([float(r.get("forecasts", {}).get(t, np.nan)) for r in series], dtype=float)
        cur = cur[np.isfinite(cur)]

        ref_mean = float(np.mean(ref)) if len(ref) else 0.0
        ref_std = float(np.std(ref)) if len(ref) else 1.0
        ref_std = ref_std if ref_std > 1e-6 else 1.0
        cur_mean = float(np.mean(cur)) if len(cur) else 0.0
        z_shift = abs(cur_mean - ref_mean) / ref_std
        psi_val = _psi(ref, cur)

        if psi_val >= 0.25 or z_shift >= 2.5:
            status = "DRIFT"
        elif psi_val >= 0.10 or z_shift >= 1.5:
            status = "WARNING"
        else:
            status = "OK"
        statuses.append(status)

        per_target[t] = {
            "psi": round(psi_val, 4),
            "z_shift": round(float(z_shift), 4),
            "ref_mean": round(ref_mean, 4),
            "forecast_mean": round(cur_mean, 4),
            "status": status,
        }

    overall = "DRIFT" if "DRIFT" in statuses else ("WARNING" if "WARNING" in statuses else "OK")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "city": forecast.get("city", "Karachi"),
        "overall_status": overall,
        "targets": per_target,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    payload = run_drift_check()
    print(f"Saved drift report -> {OUT_PATH} | overall: {payload['overall_status']}")


if __name__ == "__main__":
    main()