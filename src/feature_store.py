import os
import hopsworks
from dotenv import load_dotenv
load_dotenv()
def connect_feature_store():
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        raise ValueError("HOPSWORKS_API_KEY missing in .env")
    project = hopsworks.login(
        api_key_value=api_key
    )
    fs = project.get_feature_store()
    print("hopsworks successful connection")
    print("project name:", project.name)
    return project, fs
if __name__ == "__main__":
    connect_feature_store()
