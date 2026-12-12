
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "anomalies"
    / "anomaly_detection_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "anomalies"


def main():
    print("Loading anomaly detection results...")

    df = pd.read_csv(
        INPUT_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    )

    unusual = df[df["anomaly_label"] == -1].copy()

    # Analyse unusual observations by month and hour
    unusual["month"] = unusual.index.month
    unusual["hour"] = unusual.index.hour

    monthly = (
        unusual.groupby("month")
        .size()
        .rename("unusual_count")
    )

    hourly = (
        unusual.groupby("hour")
        .size()
        .rename("unusual_count")
    )

    monthly.to_csv(OUTPUT_DIR / "monthly_anomalies.csv")
    hourly.to_csv(OUTPUT_DIR / "hourly_anomalies.csv")

    print("\n===== UNUSUAL OBSERVATIONS BY MONTH =====")
    print(monthly)

    print("\n===== UNUSUAL OBSERVATIONS BY HOUR =====")
    print(hourly)

    print("\n===== ANOMALY SCORE SUMMARY =====")
    print(unusual["anomaly_score"].describe())

    print("\nAnalysis reports saved successfully!")


if __name__ == "__main__":
    main()
