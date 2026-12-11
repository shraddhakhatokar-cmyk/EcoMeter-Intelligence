
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "household_power_consumption.txt"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_hourly.csv"
)

MIN_VALID_READINGS = 45


def main():
    print("Loading raw dataset...")

    df = pd.read_csv(
        RAW_PATH,
        sep=";",
        na_values="?",
        low_memory=False
    )

    df["timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    df = df.drop(columns=["Date", "Time"])
    df = df.set_index("timestamp")

    print("Creating hourly dataset...")

    mean_columns = [
        "Global_active_power",
        "Global_reactive_power",
        "Voltage",
        "Global_intensity"
    ]

    sum_columns = [
        "Sub_metering_1",
        "Sub_metering_2",
        "Sub_metering_3"
    ]

    hourly_mean = df[mean_columns].resample("h").mean()
    hourly_sum = df[sum_columns].resample("h").sum(min_count=1)

    valid_counts = df.resample("h").count()

    hourly = pd.concat(
        [hourly_mean, hourly_sum],
        axis=1
    )

    # Keep an hourly value only if at least 45
    # valid minute readings are available.
    for column in df.columns:
        hourly.loc[
            valid_counts[column] < MIN_VALID_READINGS,
            column
        ] = float("nan")

    hourly.index.name = "timestamp"

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(OUTPUT_PATH)

    print("\n===== PREPROCESSING RESULTS =====")
    print("Hourly dataset shape:", hourly.shape)
    print("Missing values:\n", hourly.isnull().sum())
    print("Saved to:", OUTPUT_PATH)

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    main()
