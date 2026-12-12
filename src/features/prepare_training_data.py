
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_features.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training_dataset.csv"
)

TARGET = "Global_active_power"

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_24",
    "rolling_mean_24"
]


def main():
    print("Loading feature dataset...")

    df = pd.read_csv(
        FEATURE_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    print("Original dataset shape:", df.shape)

    required_columns = FEATURE_COLUMNS + [TARGET]

    print("\nChecking required columns...")

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("All required columns are available.")

    print("\nPreparing complete training rows...")

    training_df = df[required_columns].dropna().copy()

    print("Prepared dataset shape:", training_df.shape)

    print("\nValidating prepared dataset...")

    if training_df.isnull().any().any():
        raise ValueError("Missing values remain in training dataset.")

    if not training_df.index.is_monotonic_increasing:
        raise ValueError("Timestamps are not in chronological order.")

    if not training_df.index.is_unique:
        raise ValueError("Duplicate timestamps found.")

    print("Missing values:", training_df.isnull().sum().sum())
    print("Duplicate timestamps:", training_df.index.duplicated().sum())
    print(
        "Chronological order:",
        training_df.index.is_monotonic_increasing
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    training_df.to_csv(OUTPUT_PATH)

    print("\nTraining dataset saved to:", OUTPUT_PATH)
    print("Training dataset preparation completed successfully!")


if __name__ == "__main__":
    main()
