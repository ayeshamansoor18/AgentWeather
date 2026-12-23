
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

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


def circular_mae(actual, predicted):
    errors = np.abs((predicted - actual + 180) % 360 - 180)
    return errors.mean()


def main():
    df = pd.read_csv(DATA_PATH)
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )
    df = df.sort_values("timestamp_utc").reset_index(drop=True)

    split_index = int(len(df) * 0.8)

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    print("Training records:", len(train))
    print("Validation records:", len(test))

    results = []

    for target in TARGETS:
        actual = test[target].to_numpy()

       
        persistence = df[target].shift(1).iloc[split_index:].to_numpy()

        seasonal = df[target].shift(24).iloc[split_index:].to_numpy()

        for model_name, predicted in [
            ("Persistence", persistence),
            ("Seasonal Naive", seasonal),
        ]:
            if target == "wind_direction_10m":
                mae = circular_mae(actual, predicted)
                rmse = np.sqrt(np.mean(
                    ((predicted - actual + 180) % 360 - 180) ** 2
                ))
            else:
                mae = mean_absolute_error(actual, predicted)
                rmse = np.sqrt(mean_squared_error(actual, predicted))

            results.append({
                "target": target,
                "model": model_name,
                "MAE": mae,
                "RMSE": rmse,
            })

    results_df = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)
    results_df.to_csv(RESULT_PATH, index=False)

    print("\nBASELINE RESULTS")
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()
