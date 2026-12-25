
import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = "data/processed_hourly.csv"
RESULT_PATH = "reports/recursive_forecast_results.csv"
PREDICTION_PATH = "reports/next_24h_predictions.csv"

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


def circular_errors(actual, predicted):
    return (predicted - actual + 180) % 360 - 180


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


def calculate_metrics(actual, predicted, target):
    if target == "wind_direction_10m":
        errors = circular_errors(actual, predicted)
    else:
        errors = predicted - actual

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


def main():
    df = pd.read_csv(DATA_PATH)

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )

    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    split_index = int(len(df) * 0.8)
    horizon = min(24, len(df) - split_index)

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:split_index + horizon].copy()

    print("Training records:", len(train))
    print("Forecast horizon:", horizon, "hours")

    # Build leakage-free supervised training features
    X = []
    Y = {target: [] for target in TARGETS}
    Y["wind_direction_sin"] = []
    Y["wind_direction_cos"] = []

    for i in range(24, len(train)):
        history = train.iloc[:i]

        features = make_features(
            history,
            train.iloc[i]["timestamp_utc"]
        )

        X.append(features)

        for target in TARGETS:
            value = train.iloc[i][target]

            if target == "wind_direction_10m":
                radians = np.deg2rad(value)
                Y["wind_direction_sin"].append(np.sin(radians))
                Y["wind_direction_cos"].append(np.cos(radians))
            else:
                Y[target].append(value)

    X_train = pd.DataFrame(X)

    models = {}

    for target in TARGETS:
        print(f"\nTraining model: {target}")

        if target == "wind_direction_10m":
            models[target] = [
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_split=5,
                    random_state=42,
                    n_jobs=-1
                ),
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_split=5,
                    random_state=42,
                    n_jobs=-1
                )
            ]

            models[target][0].fit(
                X_train, Y["wind_direction_sin"]
            )
            models[target][1].fit(
                X_train, Y["wind_direction_cos"]
            )

        else:
            model = RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )

            model.fit(X_train, Y[target])
            models[target] = model

    # Recursive 24-hour forecasting
    history = train[TARGETS + ["timestamp_utc"]].copy()
    predictions = []

    for _, test_row in test.iterrows():
        timestamp = test_row["timestamp_utc"]

        features = pd.DataFrame([
            make_features(history, timestamp)
        ])

        next_values = {}

        for target in TARGETS:
            if target == "wind_direction_10m":
                sin_value = models[target][0].predict(features)[0]
                cos_value = models[target][1].predict(features)[0]

                direction = np.rad2deg(
                    np.arctan2(sin_value, cos_value)
                ) % 360

                next_values[target] = direction

            else:
                value = models[target].predict(features)[0]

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

        predictions.append({
            "timestamp_utc": timestamp,
            **next_values
        })

        new_row = pd.DataFrame([{
            **next_values,
            "timestamp_utc": timestamp
        }])

        history = pd.concat(
            [history, new_row], ignore_index=True
        )

    predictions_df = pd.DataFrame(predictions)

    # Compare all models on exactly the same 24 hours
    results = []

    for target in TARGETS:
        actual = test[target].to_numpy()
        rf_pred = predictions_df[target].to_numpy()

        baseline_predictions = {
            "Persistence": np.repeat(
                train[target].iloc[-1], horizon
            ),
            "Seasonal Naive": train[target].iloc[-24:].to_numpy()[:horizon]
        }

        for model_name, predicted in {
            **baseline_predictions,
            "Recursive Random Forest": rf_pred
        }.items():

            mae, rmse = calculate_metrics(
                actual, predicted, target
            )

            results.append({
                "target": target,
                "model": model_name,
                "MAE": mae,
                "RMSE": rmse
            })

    results_df = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(RESULT_PATH, index=False)
    predictions_df.to_csv(PREDICTION_PATH, index=False)

    print("\n24-HOUR FORECAST RESULTS")
    print(results_df.to_string(index=False))

    print("\nForecasts saved:", PREDICTION_PATH)
    print("Metrics saved:", RESULT_PATH)


if __name__ == "__main__":
    main()
