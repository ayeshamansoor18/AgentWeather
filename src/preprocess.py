
import os
import pandas as pd


def preprocess_weather_data(
    input_path="data/raw_hourly.csv",
    output_path="data/processed_hourly.csv",
):
    
    df = pd.read_csv(input_path)

   
    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    )
    df = df.dropna(axis=1, how="all")
    df = df.drop_duplicates(
        subset=["timestamp_utc"]
    )
    df = df.sort_values(
        "timestamp_utc"
    ).reset_index(drop=True)
    df["hour"] = df["timestamp_utc"].dt.hour
    df["day_of_week"] = df["timestamp_utc"].dt.dayofweek
    df["month"] = df["timestamp_utc"].dt.month
    lag_columns = [
        "temperature_2m",
        "us_aqi",
        "pm2_5"
    ]

    for col in lag_columns:
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_3"] = df[col].shift(3)
        df[f"{col}_lag_24"] = df[col].shift(24)
    for col in lag_columns:
        df[f"{col}_rolling_mean_3"] = (
            df[col].shift(1).rolling(window=3).mean())
    df = df.dropna().reset_index(drop=True)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_csv(output_path, index=False)

    print("Preprocessing completed successfully!")
    print("Final dataset shape:", df.shape)
    print("Saved to:", output_path)

    return df


if __name__ == "__main__":
    preprocess_weather_data()
