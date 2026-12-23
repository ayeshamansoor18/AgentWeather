
import os
import pandas as pd
import hopsworks
from dotenv import load_dotenv

load_dotenv()


def main():
    project = hopsworks.login(
        api_key_value=os.getenv("HOPSWORKS_API_KEY")
    )
    fs = project.get_feature_store()

    datasets = {
        "raw_weather_features": {
            "path": "data/raw_hourly.csv",
            "description": "Raw hourly weather and air quality observations"
        },
        "processed_weather_features": {
            "path": "data/processed_hourly.csv",
            "description": "Cleaned weather data with engineered ML features"
        }
    }

    # Upload ONLY processed dataset.
    # Raw dataset has already been uploaded successfully.
    name = "processed_weather_features"
    config = datasets[name]

    df = pd.read_csv(config["path"])

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], utc=True
    ).dt.tz_localize(None)

    if df.isnull().sum().sum() > 0:
        raise ValueError("Missing values found.")

    if df["timestamp_utc"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    fg = fs.get_or_create_feature_group(
        name=name,
        version=1,
        description=config["description"],
        primary_key=["timestamp_utc"],
        event_time="timestamp_utc",
        online_enabled=False,
        time_travel_format="HUDI"
    )

    fg.insert(
        df,
        write_options={"wait_for_job": True}
    )

    print(f"{name}: Uploaded {len(df)} records.")
    print("Processed Feature Group upload completed!")


if __name__ == "__main__":
    main()
