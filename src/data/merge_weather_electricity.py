
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ELECTRICITY_FILE = (
    PROJECT_ROOT / "data" / "processed" / "household_power_hourly.csv"
)
WEATHER_FILE = PROJECT_ROOT / "data" / "raw" / "pune_hourly_weather.csv"
OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "household_weather_combined.csv"
)


def main():
    print("Loading electricity and weather datasets...")

    electricity = pd.read_csv(
        ELECTRICITY_FILE,
        index_col=0,
        parse_dates=True
    )
    electricity.index.name = "time"

    weather = pd.read_csv(
        WEATHER_FILE,
        parse_dates=["time"]
    )

    # Match records using their hourly timestamps.
    combined = electricity.join(
        weather.set_index("time"),
        how="left"
    )

    total = len(combined)
    matched = combined["temperature_2m"].notna().sum()
    unmatched = total - matched

    print("\nMerge report")
    print("Electricity rows:", total)
    print("Matched weather rows:", matched)
    print("Unmatched rows:", unmatched)
    print("Weather coverage:", round(matched / total * 100, 2), "%")

    print("\nMissing values after merge:")
    print(combined.isna().sum())

    combined.to_csv(OUTPUT_FILE)

    print("\nCombined dataset saved to:")
    print(OUTPUT_FILE)
    print("\nFinal shape:", combined.shape)
    print("\nFirst 5 rows:")
    print(combined.head())


if __name__ == "__main__":
    main()
