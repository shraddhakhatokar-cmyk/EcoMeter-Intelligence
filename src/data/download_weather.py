
from pathlib import Path
import requests
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "pune_hourly_weather.csv"

URL = "https://archive-api.open-meteo.com/v1/archive"

PARAMS = {
    "latitude": 18.5204,
    "longitude": 73.8567,
    "start_date": "2006-12-16",
    "end_date": "2010-11-26",
    "hourly": "temperature_2m,relative_humidity_2m",
    "timezone": "Asia/Kolkata",
    "models": "era5"
}


def main():
    print("Downloading historical weather data...")

    response = requests.get(URL, params=PARAMS, timeout=120)
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(f"Unexpected API response: {data}")

    weather = pd.DataFrame(data["hourly"])
    weather["time"] = pd.to_datetime(weather["time"])

    weather.to_csv(OUTPUT_FILE, index=False)

    print("\nWeather download successful!")
    print("Rows:", len(weather))
    print("Columns:", list(weather.columns))
    print("Date range:", weather["time"].min(), "to", weather["time"].max())
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
