
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAINING_FILE = (
    PROJECT_ROOT / "data" / "processed" / "training_dataset.csv"
)
WEATHER_FILE = (
    PROJECT_ROOT / "data" / "processed" / "household_weather_combined.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "weather_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading datasets...")

    training = pd.read_csv(
        TRAINING_FILE, index_col=0, parse_dates=True
    )
    weather = pd.read_csv(
        WEATHER_FILE, index_col=0, parse_dates=True
    )

    weather_features = weather[
        ["temperature_2m", "relative_humidity_2m"]
    ]

    combined = training.join(weather_features, how="left")

    if combined[["temperature_2m", "relative_humidity_2m"]].isna().any().any():
        raise ValueError("Missing weather values found!")

    if combined.index.duplicated().any():
        raise ValueError("Duplicate timestamps found!")

    # Preserve the original chronological 70/15/15 split.
    total = len(combined)
    train_end = int(total * 0.70)
    validation_end = train_end + (total - train_end) // 2

    train = combined.iloc[:train_end]
    validation = combined.iloc[train_end:validation_end]
    test = combined.iloc[validation_end:]

    combined.to_csv(OUTPUT_DIR / "weather_training_dataset.csv")
    train.to_csv(OUTPUT_DIR / "weather_train.csv")
    validation.to_csv(OUTPUT_DIR / "weather_validation.csv")
    test.to_csv(OUTPUT_DIR / "weather_test.csv")

    print("\nWeather dataset created successfully!")
    print("Total records:", total)
    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Test records:", len(test))
    print("Weather features added: 2")
    print("\nMissing values:")
    print(combined.isna().sum())
    print("\nSaved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
