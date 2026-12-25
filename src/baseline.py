
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_PATH = "data/processed_hourly.csv"
RESULT_PATH = "reports/baseline_results.csv"

TARGETS = [
    "temperature_2m",
    "us_aqi",
    "precipitation",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
]

HORIZON = 24


def calculate_metrics(actual, predicted, target):

    if target == "wind_direction_10m":
        errors = (predicted - actual + 180) % 360 - 180

        mae = np.mean(np.abs(errors))
        rmse = np.sqrt(np.mean(errors ** 2))

        return mae, rmse, np.nan

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


def main():

    df = pd.read_csv(DATA_PATH)

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )

    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    split_index = len(df) - HORIZON

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    if len(train) < 24 or len(test) != HORIZON:
        raise ValueError("Insufficient data for 24-hour evaluation.")

    print("Training records:", len(train))
    print("Testing records:", len(test))

    results = []

    for target in TARGETS:

        actual = test[target].to_numpy()

        predictions = {
            "Persistence": np.repeat(
                train[target].iloc[-1], HORIZON
            ),
            "Seasonal Naive": train[target].iloc[-24:].to_numpy()
        }

        for model_name, predicted in predictions.items():

            mae, rmse, r2 = calculate_metrics(
                actual, predicted, target
            )

            results.append({
                "target": target,
                "model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            })

    results_df = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(RESULT_PATH, index=False)

    print("\nBASELINE COMPARISON")
    print(results_df.to_string(index=False))

    print("\nSaved:", RESULT_PATH)


if __name__ == "__main__":
    main()
