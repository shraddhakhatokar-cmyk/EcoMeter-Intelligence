
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "anomalies"
    / "validation_anomaly_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "anomalies"


def main():
    print("Loading calibrated validation results...")

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    )

    df["is_unusual"] = df["is_unusual"].astype(bool)

    # Group by year and month
    monthly = (
        df.groupby(df.index.to_period("M"))["is_unusual"]
        .agg(["sum", "count", "mean"])
        .reset_index()
    )

    monthly.rename(
        columns={
            "timestamp": "year_month",
            "sum": "unusual_count",
            "count": "total_observations",
            "mean": "unusual_rate"
        },
        inplace=True
    )

    monthly["unusual_rate"] *= 100

    # Group by hour of day
    hourly = (
        df.groupby(df.index.hour)["is_unusual"]
        .agg(["sum", "count", "mean"])
        .reset_index()
    )

    hourly.rename(
        columns={
            "timestamp": "hour",
            "sum": "unusual_count",
            "count": "total_observations",
            "mean": "unusual_rate"
        },
        inplace=True
    )

    hourly["unusual_rate"] *= 100

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    monthly.to_csv(
        OUTPUT_DIR / "monthly_anomaly_rates.csv",
        index=False
    )

    hourly.to_csv(
        OUTPUT_DIR / "hourly_anomaly_rates.csv",
        index=False
    )

    print("\n--- Monthly Anomaly Rates ---")
    print(monthly.to_string(index=False))

    print("\n--- Hourly Anomaly Rates ---")
    print(hourly.to_string(index=False))

    print("\nAnalysis completed successfully!")


if __name__ == "__main__":
    main()
