import os
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DATA_PATH = "data/processed_hourly.csv"
RESULT_PATH = "reports/rolling_validation_results.csv"
SUMMARY_PATH = "reports/model_comparison.csv"
BEST_PATH = "reports/best_models.csv"

TARGETS = [
    "temperature_2m", "us_aqi", "precipitation",
    "relative_humidity_2m", "uv_index",
    "wind_speed_10m", "wind_direction_10m",
]
HORIZON = 24
FOLD_ORIGINS = [96, 120, 144]
LOOKBACK = 24


class LSTMForecaster(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def circular_diff_deg(a, b):
    return ((a - b + 180.0) % 360.0) - 180.0


def calc_metrics(y_true, y_pred, is_wind=False):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if is_wind:
        err = circular_diff_deg(y_true, y_pred)
        return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2))), float("nan")
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 1e-12 else float("nan")
    return mae, rmse, r2


def make_row_features(hist_vals, hist_ts, target):
    ts = hist_ts[-1]
    feats = [
        np.sin(2 * np.pi * ts.hour / 24),
        np.cos(2 * np.pi * ts.hour / 24),
        np.sin(2 * np.pi * ts.dayofweek / 7),
        np.cos(2 * np.pi * ts.dayofweek / 7),
    ]
    if target == "wind_direction_10m":
        rad = np.deg2rad(hist_vals)
        for lag in [1, 3, 24]:
            feats.extend([np.sin(rad[-lag]), np.cos(rad[-lag])])
    else:
        for lag in [1, 3, 24]:
            feats.append(hist_vals[-lag])
        feats.append(float(np.mean(hist_vals[-3:])))
    return np.asarray(feats, dtype=float)


def fit_tabular_models(hist_df, target):
    vals = hist_df[target].to_numpy(dtype=float)
    ts = pd.to_datetime(hist_df["timestamp_utc"]).tolist()
    X, y = [], []
    for i in range(LOOKBACK, len(vals)):
        X.append(make_row_features(vals[:i], ts[:i], target))
        if target == "wind_direction_10m":
            rad = np.deg2rad(vals[i])
            y.append([np.sin(rad), np.cos(rad)])
        else:
            y.append(vals[i])
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    ridge.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
    rf.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
    return ridge, rf


def fit_lstm(hist_df, target):
    torch.manual_seed(42)
    vals = hist_df[target].to_numpy(dtype=float)
    if target == "wind_direction_10m":
        rad = np.deg2rad(vals)
        series = np.column_stack([np.sin(rad), np.cos(rad)])
        mean, std = None, None
    else:
        mean, std = float(np.mean(vals)), float(np.std(vals))
        std = std if std > 1e-8 else 1.0
        series = ((vals - mean) / std).reshape(-1, 1)

    X, Y = [], []
    for i in range(LOOKBACK, len(series)):
        X.append(series[i - LOOKBACK:i])
        Y.append(series[i])
    if len(X) < 8:
        return None

    X_t = torch.tensor(np.asarray(X), dtype=torch.float32)
    Y_t = torch.tensor(np.asarray(Y), dtype=torch.float32)
    model = LSTMForecaster(series.shape[1], series.shape[1], hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(40):
        opt.zero_grad()
        loss = loss_fn(model(X_t), Y_t)
        loss.backward()
        opt.step()
    return (model, series, mean, std)


def fit_sarimax(hist_vals):
    try:
        model = SARIMAX(
            hist_vals,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.fit(disp=False)
    except Exception:
        return None


def predict_recursive_24h(hist_df, target, ridge, rf, lstm_pack, sarimax_fit):
    vals = hist_df[target].to_numpy(dtype=float).tolist()
    ts = pd.to_datetime(hist_df["timestamp_utc"]).tolist()
    is_wind = target == "wind_direction_10m"

    pers_preds, seas_preds, ridge_preds, rf_preds, lstm_preds = [], [], [], [], []
    last_val = vals[-1]
    seas_hist = list(vals)

    lstm_seq = None
    if lstm_pack is not None:
        lstm_model, base_series, mean, std = lstm_pack
        lstm_seq = base_series[-LOOKBACK:].copy()
        lstm_model.eval()

    for _ in range(HORIZON):
        next_ts = ts[-1] + pd.Timedelta(hours=1)
        pers_preds.append(last_val)
        seas_preds.append(seas_hist[-HORIZON] if len(seas_hist) >= HORIZON else seas_hist[-1])

        x_row = make_row_features(np.asarray(vals, dtype=float), ts, target).reshape(1, -1)
        r_out = ridge.predict(x_row)[0]
        f_out = rf.predict(x_row)[0]

        if is_wind:
            r_val = float(np.rad2deg(np.arctan2(r_out[0], r_out[1])) % 360.0)
            f_val = float(np.rad2deg(np.arctan2(f_out[0], f_out[1])) % 360.0)
        else:
            r_val = float(r_out)
            f_val = float(f_out)

        ridge_preds.append(r_val)
        rf_preds.append(f_val)

        if lstm_seq is not None:
            with torch.no_grad():
                out = lstm_model(torch.tensor(lstm_seq[None, :, :], dtype=torch.float32)).numpy()[0]
            if is_wind:
                norm = np.hypot(out[0], out[1]) + 1e-8
                out_norm = out / norm
                l_val = float(np.rad2deg(np.arctan2(out_norm[0], out_norm[1])) % 360.0)
                lstm_seq = np.vstack([lstm_seq[1:], out_norm])
            else:
                l_val = float(out[0] * std + mean)
                lstm_seq = np.vstack([lstm_seq[1:], [out[0]]])
            lstm_preds.append(l_val)
        else:
            lstm_preds.append(f_val)

        vals.append(f_val)
        seas_hist.append(f_val)
        ts.append(next_ts)

    if sarimax_fit is not None:
        try:
            s_preds = np.asarray(sarimax_fit.forecast(steps=HORIZON), dtype=float)
            if is_wind:
                s_preds = s_preds % 360.0
        except Exception:
            s_preds = np.asarray(seas_preds, dtype=float)
    else:
        s_preds = np.asarray(seas_preds, dtype=float)

    return {
        "Persistence": np.asarray(pers_preds, dtype=float),
        "Seasonal Naive": np.asarray(seas_preds, dtype=float),
        "SARIMAX": s_preds,
        "Ridge": np.asarray(ridge_preds, dtype=float),
        "Random Forest": np.asarray(rf_preds, dtype=float),
        "LSTM": np.asarray(lstm_preds, dtype=float),
    }


def main():
    os.makedirs("reports", exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    rows = []
    for fold_idx, origin in enumerate(FOLD_ORIGINS, start=1):
        if origin + HORIZON > len(df):
            continue
        hist_df = df.iloc[:origin].copy()
        test_df = df.iloc[origin:origin + HORIZON].copy()

        for target in TARGETS:
            is_wind = target == "wind_direction_10m"
            y_true = test_df[target].to_numpy(dtype=float)

            ridge, rf = fit_tabular_models(hist_df, target)
            lstm_pack = fit_lstm(hist_df, target)
            sarimax_fit = fit_sarimax(hist_df[target].to_numpy(dtype=float))

            preds = predict_recursive_24h(hist_df, target, ridge, rf, lstm_pack, sarimax_fit)
            for model_name, y_pred in preds.items():
                mae, rmse, r2 = calc_metrics(y_true, y_pred, is_wind=is_wind)
                rows.append({
                    "fold": fold_idx,
                    "origin": origin,
                    "target": target,
                    "model": model_name,
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULT_PATH, index=False)

    summary_df = (
        res_df.groupby(["target", "model"], as_index=False)[["MAE", "RMSE", "R2"]]
        .mean()
        .sort_values(["target", "MAE"])
    )
    summary_df.to_csv(SUMMARY_PATH, index=False)

    best_df = (
        summary_df.sort_values(["target", "MAE"])
        .groupby("target", as_index=False)
        .first()[["target", "model", "MAE", "RMSE", "R2"]]
    )
    best_df.to_csv(BEST_PATH, index=False)

    print("Saved:", RESULT_PATH)
    print("Saved:", SUMMARY_PATH)
    print("Saved:", BEST_PATH)
    print("\nBEST MODEL PER TARGET")
    print(best_df.to_string(index=False))


if __name__ == "__main__":
    main()
    