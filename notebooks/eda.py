import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw_hourly.csv")
df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"])

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nSummary statistics:\n", df.describe())

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Hourly Weather & AQI Overview", fontsize=14)

plots = [
    ("temperature_2m", "Temperature (2m, °C)", "tab:red"),
    ("us_aqi", "US AQI", "tab:purple"),
    ("relative_humidity_2m", "Relative Humidity (%)", "tab:blue"),
    ("wind_speed_10m", "Wind Speed (10m)", "tab:green")
]

for ax, (column, title, color) in zip(axes.flat, plots):
    if column in df.columns:
        ax.plot(df["timestamp_utc"], df[column], color=color)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.show()
