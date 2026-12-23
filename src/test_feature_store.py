import os
import hopsworks
from dotenv import load_dotenv
load_dotenv()

project = hopsworks.login(
    api_key_value=os.getenv("HOPSWORKS_API_KEY")
)

fs = project.get_feature_store()

for name, expected in [
    ("raw_weather_features", 192),
    ("processed_weather_features", 168)
]:
    fg = fs.get_feature_group(name=name, version=1)
    df = fg.read()

    print(f"\n{name}")
    print("retrieved records:", len(df))
    print("expected records:", expected)
    print("check:", "pass" if len(df) == expected else "fail")