
import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ================= CONFIGURATION =================

DATA_PATH = "data/processed_hourly.csv"
RESULT_PATH = "reports/rolling_validation_results.csv"

TARGETS = [
    "temperature_2m",
    "us_aqi",
    "precipitation",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
]

LAGS = [1, 3, 24]
HORIZON = 24
FOLD_ORIGINS = [96, 120, 144]

SEQUENCE_LENGTH = 24
LSTM_EPOCHS = 60

DEVICE = torch.device("cpu")


# ================= REPRODUCIBILITY =================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ================= FEATURE ENGINEERING =================

def make_features(history, timestamp):
    row = {
        "hour": timestamp.hour,
        "day_of_week": timestamp.dayofweek,
        "month": timestamp.month,
    }

    for target in TARGETS:
        values = history[target].to_numpy()

        if target == "wind_direction_10m":
            radians = np.deg2rad(values)

            for lag in LAGS:
                row[f"wind_sin_lag_{lag}"] = np.sin(radians[-lag])
                row[f"wind_cos_lag_{lag}"] = np.cos(radians[-lag])
        else:
            for lag in LAGS:
                row[f"{target}_lag_{lag}"] = values[-lag]

            row[f"{target}_rolling_mean_3"] = np.mean(values[-3:])

    return row


# ================= METRICS =================

def circular_errors(actual, predicted):
    return (predicted - actual + 180) % 360 - 180


def calculate_metrics(actual, predicted, target):
    if target == "wind_direction_10m":
        errors = circular_errors(actual, predicted)
    else:
        errors = predicted - actual

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


# ================= RANDOM FOREST AND RIDGE =================

def train_models(history):
    X = []
    Y = {target: [] for target in TARGETS}
    Y["wind_direction_sin"] = []
    Y["wind_direction_cos"] = []

    for i in range(24, len(history)):
        features = make_features(
            history.iloc[:i],
            history.iloc[i]["timestamp_utc"]
        )
        X.append(features)

        for target in TARGETS:
            value = history.iloc[i][target]

            if target == "wind_direction_10m":
                radians = np.deg2rad(value)
                Y["wind_direction_sin"].append(np.sin(radians))
                Y["wind_direction_cos"].append(np.cos(radians))
            else:
                Y[target].append(value)

    X = pd.DataFrame(X)
    models = {}

    for target in TARGETS:
        labels = (
            ["wind_direction_sin", "wind_direction_cos"]
            if target == "wind_direction_10m"
            else [target]
        )

        rf_models = []
        ridge_models = []

        for label in labels:
            rf = RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_split=5,
                random_state=42,
                n_jobs=1
            )
            rf.fit(X, Y[label])
            rf_models.append(rf)

            ridge = make_pipeline(
                StandardScaler(),
                Ridge(alpha=1.0)
            )
            ridge.fit(X, Y[label])
            ridge_models.append(ridge)

        if target == "wind_direction_10m":
            models[target] = rf_models
            models[f"{target}_ridge"] = ridge_models
        else:
            models[target] = rf_models[0]
            models[f"{target}_ridge"] = ridge_models[0]

    return models


# ================= RECURSIVE FORECASTING =================

def forecast_recursive(history, models, future_timestamps, model_type="rf"):
    predictions = []
    history = history.copy()

    for timestamp in future_timestamps:
        features = pd.DataFrame([
            make_features(history, timestamp)
        ])

        next_values = {}

        for target in TARGETS:
            model_key = (
                target if model_type == "rf"
                else f"{target}_ridge"
            )

            if target == "wind_direction_10m":
                sin_value = models[model_key][0].predict(features)[0]
                cos_value = models[model_key][1].predict(features)[0]

                value = np.rad2deg(
                    np.arctan2(sin_value, cos_value)
                ) % 360
            else:
                value = models[model_key].predict(features)[0]

            if target in [
                "precipitation",
                "uv_index",
                "wind_speed_10m",
                "us_aqi"
            ]:
                value = max(0, value)

            if target == "relative_humidity_2m":
                value = np.clip(value, 0, 100)

            next_values[target] = value

        predictions.append(next_values)

        new_row = {
            **next_values,
            "timestamp_utc": timestamp
        }

        history = pd.concat(
            [history, pd.DataFrame([new_row])],
            ignore_index=True
        )

    return pd.DataFrame(predictions)


# ================= LSTM DATA PREPARATION =================

def to_lstm_values(history):
    values = history[TARGETS].copy()

    direction = np.deg2rad(values["wind_direction_10m"])

    values["wind_sin"] = np.sin(direction)
    values["wind_cos"] = np.cos(direction)

    values = values.drop(columns=["wind_direction_10m"])

    columns = [
        "temperature_2m",
        "us_aqi",
        "precipitation",
        "relative_humidity_2m",
        "uv_index",
        "wind_speed_10m",
        "wind_sin",
        "wind_cos"
    ]

    return values[columns].to_numpy(dtype=np.float32)


# ================= LSTM MODEL =================

class WeatherLSTM(nn.Module):

    def __init__(self, input_size=8, hidden_size=32):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, 8)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


def train_lstm(history):
    values = to_lstm_values(history)

    X, Y = [], []

    for i in range(SEQUENCE_LENGTH, len(values)):
        X.append(values[i - SEQUENCE_LENGTH:i])
        Y.append(values[i])

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(values)
    y_scaler.fit(Y)

    X_scaled = x_scaler.transform(
        X.reshape(-1, 8)
    ).reshape(X.shape)

    Y_scaled = y_scaler.transform(Y)

    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    Y_tensor = torch.tensor(Y_scaled, dtype=torch.float32)

    set_seed()

    model = WeatherLSTM().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    loss_function = nn.MSELoss()

    model.train()

    for epoch in range(LSTM_EPOCHS):
        optimizer.zero_grad()

        predictions = model(X_tensor)
        loss = loss_function(predictions, Y_tensor)

        loss.backward()
        optimizer.step()

    return model, x_scaler, y_scaler


# ================= LSTM FORECASTING =================

def forecast_lstm(
    history,
    model,
    x_scaler,
    y_scaler,
    future_timestamps
):
    predictions = []
    history = history.copy()

    model.eval()

    for timestamp in future_timestamps:
        values = to_lstm_values(history)

        last_sequence = values[-SEQUENCE_LENGTH:]

        scaled_sequence = x_scaler.transform(last_sequence)

        X_tensor = torch.tensor(
            scaled_sequence[np.newaxis, :, :],
            dtype=torch.float32
        ).to(DEVICE)

        with torch.no_grad():
            scaled_prediction = model(X_tensor).cpu().numpy()

        next_values = y_scaler.inverse_transform(
            scaled_prediction
        )[0]

        direction = np.rad2deg(
            np.arctan2(next_values[6], next_values[7])
        ) % 360

        next_row = {
            "temperature_2m": next_values[0],
            "us_aqi": max(0, next_values[1]),
            "precipitation": max(0, next_values[2]),
            "relative_humidity_2m": np.clip(next_values[3], 0, 100),
            "uv_index": max(0, next_values[4]),
            "wind_speed_10m": max(0, next_values[5]),
            "wind_direction_10m": direction
        }

        predictions.append(next_row)

        history = pd.concat(
            [
                history,
                pd.DataFrame([{
                    **next_row,
                    "timestamp_utc": timestamp
                }])
            ],
            ignore_index=True
        )

    return pd.DataFrame(predictions)


# ================= SARIMAX =================

def sarimax_forecast(history, target, horizon):

    values = history[target].to_numpy()

    def fit_and_forecast(series):
        model = SARIMAX(
            series,
            order=(1, 0, 0),
            seasonal_order=(0, 0, 0, 0),
            enforce_stationarity=True,
            enforce_invertibility=True
        )

        fitted = model.fit(disp=False)

        return np.asarray(
            fitted.forecast(steps=horizon)
        )

    if target == "wind_direction_10m":
        radians = np.deg2rad(values)

        sin_pred = fit_and_forecast(np.sin(radians))
        cos_pred = fit_and_forecast(np.cos(radians))

        predictions = np.rad2deg(
            np.arctan2(sin_pred, cos_pred)
        ) % 360

    else:
        predictions = fit_and_forecast(values)

    if target == "temperature_2m":
        predictions = np.clip(predictions, -10, 60)

    if target in [
        "precipitation",
        "uv_index",
        "wind_speed_10m",
        "us_aqi"
    ]:
        predictions = np.maximum(predictions, 0)

    if target == "relative_humidity_2m":
        predictions = np.clip(predictions, 0, 100)

    return predictions


# ================= MAIN ROLLING VALIDATION =================

def main():

    set_seed()

    df = pd.read_csv(DATA_PATH)

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"],
        utc=True
    )

    df = df.sort_values(
        "timestamp_utc"
    ).reset_index(drop=True)

    all_results = []

    for fold_number, origin in enumerate(FOLD_ORIGINS, start=1):

        print(f"\n========== FOLD {fold_number} ==========")

        train = df.iloc[:origin].copy()
        test = df.iloc[origin:origin + HORIZON].copy()

        print("Training records:", len(train))
        print("Validation records:", len(test))

        if len(test) != HORIZON:
            print("Skipping incomplete fold.")
            continue

        history = train[["timestamp_utc"] + TARGETS].copy()
        timestamps = test["timestamp_utc"].tolist()

        # Train Random Forest and Ridge
        models = train_models(history)

        # Train LSTM
        print("Training LSTM...")
        lstm_model, lstm_x_scaler, lstm_y_scaler = train_lstm(history)

        # Random Forest forecast
        rf_predictions = forecast_recursive(
            history,
            models,
            timestamps,
            model_type="rf"
        )

        # Ridge forecast
        ridge_predictions = forecast_recursive(
            history,
            models,
            timestamps,
            model_type="ridge"
        )

        # LSTM forecast
        lstm_predictions = forecast_lstm(
            history,
            lstm_model,
            lstm_x_scaler,
            lstm_y_scaler,
            timestamps
        )

        for target in TARGETS:

            actual = test[target].to_numpy()

            sarimax_predictions = sarimax_forecast(
                history,
                target,
                HORIZON
            )

            baseline_predictions = {

                "Persistence": np.repeat(
                    history[target].iloc[-1],
                    HORIZON
                ),

                "Seasonal Naive": history[target].iloc[-24:].to_numpy(),

                "Recursive Random Forest": (
                    rf_predictions[target].to_numpy()
                ),

                "Recursive Ridge": (
                    ridge_predictions[target].to_numpy()
                ),

                "SARIMAX": sarimax_predictions,

                "LSTM": (
                    lstm_predictions[target].to_numpy()
                )
            }

            for model_name, predicted in baseline_predictions.items():

                mae, rmse = calculate_metrics(
                    actual,
                    predicted,
                    target
                )

                all_results.append({
                    "fold": fold_number,
                    "target": target,
                    "model": model_name,
                    "MAE": mae,
                    "RMSE": rmse
                })

                print(
                    f"{target} | {model_name} | "
                    f"MAE: {mae:.3f} | RMSE: {rmse:.3f}"
                )

    results = pd.DataFrame(all_results)

    os.makedirs("reports", exist_ok=True)

    results.to_csv(
        RESULT_PATH,
        index=False
    )

    summary = (
        results.groupby(["target", "model"])[["MAE", "RMSE"]]
        .mean()
        .reset_index()
    )

    print("\n========== OVERALL RESULTS ==========")
    print(summary.to_string(index=False))

    print("\nSaved to:", RESULT_PATH)


if __name__ == "__main__":
    main()
