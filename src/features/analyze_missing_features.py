
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_hourly.csv"
)

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_features.csv"
)


def main():
    print("Loading datasets...")

    original = pd.read_csv(
        DATA_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    features = pd.read_csv(
        FEATURE_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    target = "Global_active_power"

    print("\n===== ORIGINAL TARGET MISSING VALUES =====")
    print("Missing target readings:", original[target].isna().sum())

    print("\n===== FEATURE MISSING VALUES =====")
    columns = [
        target,
        "lag_1",
        "lag_24",
        "rolling_mean_24"
    ]

    print(features[columns].isnull().sum())

    print("\n===== MISSING VALUE OVERLAP =====")

    target_missing = features[target].isna()

    for column in ["lag_1", "lag_24", "rolling_mean_24"]:
        feature_missing = features[column].isna()

        overlap = (target_missing & feature_missing).sum()
        only_feature = (~target_missing & feature_missing).sum()

        print(f"\n{column}:")
        print("Missing along with target:", overlap)
        print("Missing while target is available:", only_feature)

    print("\n===== USABLE TARGET ROWS =====")

    usable_target = features[target].notna()

    print("Total rows:", len(features))
    print("Rows with available target:", usable_target.sum())
    print("Rows with missing target:", (~usable_target).sum())

    model_columns = [
        "hour",
        "day_of_week",
        "is_weekend",
        "month",
        "lag_1",
        "lag_24",
        "rolling_mean_24",
        target
    ]

    complete_rows = features[model_columns].notna().all(axis=1)

    print("\nRows complete across all model columns:", complete_rows.sum())
    print("Rows excluded due to missing values:", (~complete_rows).sum())

    print("\nMissing-value analysis completed successfully!")


if __name__ == "__main__":
    main()
