from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed_hourly.csv"
BEST_MODELS_PATH = ROOT / "reports" / "best_models.csv"
MODELS_DIR = ROOT / "models"

FEATURE_DROP_COLS = {"timestamp", "time", "datetime", "date"}


class LSTMForecaster(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def _numeric_feature_cols(df: pd.DataFrame, target: str) -> list[str]:
    cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c not in FEATURE_DROP_COLS and c != target
    ]
    return cols


def _fit_ridge_or_rf(df: pd.DataFrame, target: str, model_name: str, seq_len: int = 24) -> dict[str, Any]:
    feat_cols = _numeric_feature_cols(df, target)
    sub = df[feat_cols + [target]].ffill().bfill().dropna()
    X_raw = sub[feat_cols].to_numpy(dtype=np.float32)
    y_raw = sub[target].to_numpy(dtype=np.float32)

    if model_name == "Random Forest" and target == "wind_direction_10m":
        rad = np.deg2rad(y_raw)
        y_sin, y_cos = np.sin(rad), np.cos(rad)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_raw)
        rf_sin = RandomForestRegressor(n_estimators=100, random_state=42).fit(Xs, y_sin)
        rf_cos = RandomForestRegressor(n_estimators=100, random_state=42).fit(Xs, y_cos)
        return {
            "kind": "rf_circular",
            "features": feat_cols,
            "scaler": scaler,
            "sin_model": rf_sin,
            "cos_model": rf_cos,
            "angle_unit": "deg",
        }

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_raw)
    model = (
        Ridge(alpha=1.0).fit(Xs, y_raw)
        if model_name == "Ridge"
        else RandomForestRegressor(n_estimators=100, random_state=42).fit(Xs, y_raw)
    )
    return {"kind": "sklearn", "features": feat_cols, "scaler": scaler, "model": model}


def _fit_lstm(df: pd.DataFrame, target: str, seq_len: int = 24, epochs: int = 25) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(42)
    feat_cols = _numeric_feature_cols(df, target)
    if target not in feat_cols:
        cols = feat_cols + [target]
    else:
        cols = feat_cols
    sub = df[cols].ffill().bfill().dropna()
    vals = sub.to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(vals)
    t_idx = cols.index(target)

    X_list, y_list = [], []
    for i in range(seq_len, len(scaled)):
        X_list.append(scaled[i - seq_len : i])
        y_list.append(scaled[i, t_idx])

    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    y = torch.tensor(np.array(y_list), dtype=torch.float32)

    model = LSTMForecaster(input_size=X.shape[-1], hidden_size=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()

    meta = {
        "kind": "lstm",
        "seq_len": seq_len,
        "columns": cols,
        "target": target,
        "target_idx": t_idx,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }
    return model.state_dict(), meta


def _try_hopsworks_register(manifest_entries: list[dict[str, Any]]) -> dict[str, Any]:
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        return {"status": "fallback_local", "reason": "HOPSWORKS_API_KEY not set"}
    try:
        import hopsworks  # type: ignore

        project = hopsworks.login(api_key_value=api_key)
        mr = project.get_model_registry()
        registered = []
        for entry in manifest_entries:
            hw_model = mr.python.create_model(
                name=f"agentweather_{entry['target']}",
                metrics={"model_name": entry["model_name"]},
                description=f"AgentWeather winner for {entry['target']}",
            )
            hw_model.save(entry["artifact_dir"])
            registered.append({"target": entry["target"], "name": f"agentweather_{entry['target']}"})
        return {"status": "hopsworks_registered", "models": registered}
    except Exception as exc:
        return {"status": "fallback_local", "reason": str(exc)}


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}")
    if not BEST_MODELS_PATH.exists():
        raise FileNotFoundError(f"Missing {BEST_MODELS_PATH}")

    df = pd.read_csv(DATA_PATH)
    best_df = pd.read_csv(BEST_MODELS_PATH)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for _, row in best_df.iterrows():
        target = str(row["target"]).strip()
        model_name = str(row["model"]).strip()
        target_dir = MODELS_DIR / target
        target_dir.mkdir(parents=True, exist_ok=True)

        entry: dict[str, Any] = {
            "target": target,
            "model_name": model_name,
            "artifact_dir": str(target_dir.relative_to(ROOT)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        if model_name in {"Persistence", "Seasonal Naive"}:
            entry["kind"] = "rule_based"
            entry["season_lag"] = 24 if model_name == "Seasonal Naive" else 1
            entry["last_values"] = df[target].dropna().tail(24).tolist()
            (target_dir / "meta.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")

        elif model_name in {"Ridge", "Random Forest"}:
            bundle = _fit_ridge_or_rf(df, target, model_name)
            bundle_path = target_dir / "model.joblib"
            joblib.dump(bundle, bundle_path)
            entry["kind"] = bundle["kind"]
            entry["bundle_file"] = "model.joblib"
            (target_dir / "meta.json").write_text(
                json.dumps({k: v for k, v in entry.items()}, indent=2), encoding="utf-8"
            )

        elif model_name == "LSTM":
            state_dict, meta = _fit_lstm(df, target)
            torch.save(state_dict, target_dir / "weights.pt")
            (target_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            entry["kind"] = "lstm"
            entry["weights_file"] = "weights.pt"
            entry["meta_file"] = "meta.json"

        else:
            raise ValueError(f"Unsupported winner model '{model_name}' for target '{target}'")

        manifest.append(entry)

    registry_status = _try_hopsworks_register(manifest)
    manifest_payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(DATA_PATH.relative_to(ROOT)),
        "source_winners": str(BEST_MODELS_PATH.relative_to(ROOT)),
        "registry": registry_status,
        "models": manifest,
    }
    manifest_path = MODELS_DIR / "registry_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} target artifacts -> {manifest_path}")
    print(f"Registry status: {registry_status['status']}")


if __name__ == "__main__":
    main()