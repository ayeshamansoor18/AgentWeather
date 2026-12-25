from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed_hourly.csv"
MANIFEST_PATH = ROOT / "models" / "registry_manifest.json"
OUT_PATH = ROOT / "reports" / "forecast_24h.json"

TARGETS = [
    "precipitation",
    "relative_humidity_2m",
    "temperature_2m",
    "us_aqi",
    "uv_index",
    "wind_direction_10m",
    "wind_speed_10m",
]


class LSTMForecaster(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def _infer_timestamps(df: pd.DataFrame, horizon: int = 24) -> list[str]:
    ts_col = next((c for c in ("timestamp", "time", "datetime", "date") if c in df.columns), None)
    if ts_col:
        parsed = pd.to_datetime(df[ts_col], errors="coerce").dropna()
        if not parsed.empty:
            last_ts = parsed.iloc[-1].to_pydatetime()
            if last_ts.tzinfo is None:
                last_ts = last_ts.replace(tzinfo=timezone.utc)
            return [(last_ts + timedelta(hours=h)).isoformat() for h in range(1, horizon + 1)]
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return [(now + timedelta(hours=h)).isoformat() for h in range(1, horizon + 1)]


def _predict_lstm_step(
    state_dict: dict[str, Any],
    meta: dict[str, Any],
    history_df: pd.DataFrame,
) -> float:
    cols: list[str] = meta["columns"]
    seq_len: int = int(meta["seq_len"])
    t_idx: int = int(meta["target_idx"])
    mean = np.array(meta["scaler_mean"], dtype=np.float32)
    scale = np.where(np.array(meta["scaler_scale"], dtype=np.float32) == 0, 1.0, np.array(meta["scaler_scale"], dtype=np.float32))

    sub = history_df[cols].ffill().bfill().tail(seq_len).to_numpy(dtype=np.float32)
    if len(sub) < seq_len:
        pad = np.repeat(sub[:1], seq_len - len(sub), axis=0)
        sub = np.vstack([pad, sub])

    scaled = (sub - mean) / scale
    x = torch.tensor(scaled[None, :, :], dtype=torch.float32)

    model = LSTMForecaster(input_size=len(cols), hidden_size=32)
    model.load_state_dict(state_dict)
    model.eval()
    with torch.no_grad():
        pred_scaled = float(model(x).item())

    return pred_scaled * float(scale[t_idx]) + float(mean[t_idx])


def _predict_bundle_step(bundle: dict[str, Any], row_df: pd.DataFrame) -> float:
    feats: list[str] = bundle["features"]
    scaler = bundle["scaler"]
    x_raw = row_df[feats].ffill().bfill().tail(1).to_numpy(dtype=np.float32)
    xs = scaler.transform(x_raw)

    kind = bundle.get("kind")
    if kind == "rf_circular":
        sin_v = float(bundle["sin_model"].predict(xs)[0])
        cos_v = float(bundle["cos_model"].predict(xs)[0])
        deg = (math.degrees(math.atan2(sin_v, cos_v)) + 360.0) % 360.0
        return deg

    return float(bundle["model"].predict(xs)[0])


def main(horizon: int = 24) -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}")
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}")

    base_df = pd.read_csv(DATA_PATH).copy()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entries = {m["target"]: m for m in manifest.get("models", [])}

    # Ensure numeric target columns exist in working history
    for t in TARGETS:
        if t not in base_df.columns:
            base_df[t] = 0.0
        base_df[t] = pd.to_numeric(base_df[t], errors="coerce")
    base_df[TARGETS] = base_df[TARGETS].ffill().bfill()

    # Preload artifacts once (leakage-free: only past rows + prior recursive steps)
    loaded: dict[str, dict[str, Any]] = {}
    for t in TARGETS:
        meta_entry = entries[t]
        t_dir = ROOT / meta_entry["artifact_dir"]
        kind = meta_entry["kind"]
        item: dict[str, Any] = {"meta_entry": meta_entry, "kind": kind}
        if kind == "rule_based":
            item["meta"] = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
        elif kind == "lstm":
            item["meta"] = json.loads((t_dir / "meta.json").read_text(encoding="utf-8"))
            item["state_dict"] = torch.load(t_dir / "weights.pt", map_location="cpu")
        else:
            item["bundle"] = joblib.load(t_dir / "model.joblib")
        loaded[t] = item

    timestamps = _infer_timestamps(base_df, horizon=horizon)
    working_df = base_df.copy()
    records: list[dict[str, Any]] = []

    for step in range(horizon):
        step_preds: dict[str, float] = {}
        for t in TARGETS:
            info = loaded[t]
            kind = info["kind"]
            if kind == "rule_based":
                lag = int(info["meta"].get("season_lag", 1))
                val = float(working_df[t].iloc[-lag])
            elif kind == "lstm":
                val = _predict_lstm_step(info["state_dict"], info["meta"], working_df)
            else:
                val = _predict_bundle_step(info["bundle"], working_df)

            if t in {"precipitation", "relative_humidity_2m", "uv_index", "wind_speed_10m"}:
                val = max(0.0, val)
            if t == "relative_humidity_2m":
                val = min(100.0, val)
            if t == "wind_direction_10m":
                val = val % 360.0

            step_preds[t] = round(val, 4)

        next_row = working_df.iloc[[-1]].copy()
        for t, val in step_preds.items():
            next_row[t] = val
        working_df = pd.concat([working_df, next_row], ignore_index=True)

        records.append({
            "hour_ahead": step + 1,
            "timestamp": timestamps[step],
            "forecasts": step_preds,
        })

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "horizon_hours": horizon,
        "city": "Karachi",
        "source_dataset": str(DATA_PATH.relative_to(ROOT)),
        "models_used": {t: entries[t]["model_name"] for t in TARGETS if t in entries},
        "series": records,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {horizon}h forecast -> {OUT_PATH}")


if __name__ == "__main__":
    main()