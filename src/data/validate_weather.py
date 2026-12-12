
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILE = PROJECT_ROOT / "data" / "raw" / "pune_hourly_weather.csv"

df = pd.read_csv(FILE, parse_dates=["time"])

print("Weather dataset shape:", df.shape)
print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate timestamps:", df["time"].duplicated().sum())

print("\nTemperature summary:")
print(df["temperature_2m"].describe())

print("\nHumidity summary:")
print(df["relative_humidity_2m"].describe())

print("\nFirst 5 records:")
print(df.head())

print("\nWeather validation completed.")
