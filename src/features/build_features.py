
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_hourly.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_features.csv"
)


def load_data():
    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    )

    return df.sort_index()


def create_time_features(df):
    df = df.copy()

    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df.index.month

    return df


def create_lag_features(df):
    df = df.copy()

    target = "Global_active_power"

    # Past consumption only
    df["lag_1"] = df[target].shift(1)
    df["lag_24"] = df[target].shift(24)

    # Shift first so the current hour is excluded
    df["rolling_mean_24"] = (
        df[target]
        .shift(1)
        .rolling(window=24, min_periods=24)
        .mean()
    )

    return df


def main():
    print("Loading processed dataset...")

    df = load_data()

    print("Creating time features...")
    df = create_time_features(df)

    print("Creating lag and rolling features...")
    df = create_lag_features(df)

    print("\nFeature dataset shape:", df.shape)

    print("\nNew feature columns:")
    print([
        "hour",
        "day_of_week",
        "is_weekend",
        "month",
        "lag_1",
        "lag_24",
        "rolling_mean_24"
    ])

    print("\nMissing values in new features:")
    print(
        df[
            [
                "lag_1",
                "lag_24",
                "rolling_mean_24"
            ]
        ].isnull().sum()
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH)

    print("\nFeature dataset saved to:", OUTPUT_PATH)
    print("Feature engineering completed successfully!")


if __name__ == "__main__":
    main()
