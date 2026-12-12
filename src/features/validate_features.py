
from pathlib import Path

import numpy as np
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
    print("Loading original and feature datasets...")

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

    required_columns = [
        "hour",
        "day_of_week",
        "is_weekend",
        "month",
        "lag_1",
        "lag_24",
        "rolling_mean_24"
    ]

    print("\nChecking dataset structure...")

    assert features.index.is_unique, "Duplicate timestamps found!"
    assert features.index.is_monotonic_increasing, "Timestamps are not sorted!"
    assert len(original) == len(features), "Row count mismatch!"

    for column in required_columns:
        assert column in features.columns, f"Missing feature: {column}"

    print("PASS: Dataset structure is valid.")

    print("\nChecking time features...")

    assert np.array_equal(
        features["hour"].to_numpy(),
        features.index.hour
    )

    assert np.array_equal(
        features["day_of_week"].to_numpy(),
        features.index.day_of_week
    )

    expected_weekend = (features.index.day_of_week >= 5).astype(int)

    assert np.array_equal(
        features["is_weekend"].to_numpy(),
        expected_weekend
    )

    assert np.array_equal(
        features["month"].to_numpy(),
        features.index.month
    )

    print("PASS: Time features are correct.")

    print("\nChecking lag and rolling features...")

    expected_lag_1 = original[target].shift(1)
    expected_lag_24 = original[target].shift(24)

    expected_rolling = (
        original[target]
        .shift(1)
        .rolling(window=24, min_periods=24)
        .mean()
    )

    assert np.allclose(
        features["lag_1"],
        expected_lag_1,
        equal_nan=True
    )

    assert np.allclose(
        features["lag_24"],
        expected_lag_24,
        equal_nan=True
    )

    assert np.allclose(
        features["rolling_mean_24"],
        expected_rolling,
        equal_nan=True
    )

    print("PASS: Lag and rolling features match past data only.")

    print("\nChecking missing values...")

    print(
        features[required_columns].isnull().sum()
    )

    print("\n===== VALIDATION SUMMARY =====")
    print("Rows checked:", len(features))
    print("Columns checked:", len(features.columns))
    print("Duplicate timestamps:", features.index.duplicated().sum())
    print("Chronological order:", features.index.is_monotonic_increasing)

    print("\nAll feature validation checks passed!")


if __name__ == "__main__":
    main()
