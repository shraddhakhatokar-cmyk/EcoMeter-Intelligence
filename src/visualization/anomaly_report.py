
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANOMALY_DIR = PROJECT_ROOT / "artifacts" / "anomalies"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "visualizations"

MONTHLY_PATH = ANOMALY_DIR / "monthly_anomaly_rates.csv"
HOURLY_PATH = ANOMALY_DIR / "hourly_anomaly_rates.csv"


def main():
    print("Loading anomaly analysis results...")

    monthly = pd.read_csv(MONTHLY_PATH)
    hourly = pd.read_csv(HOURLY_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Monthly anomaly rate chart
    plt.figure(figsize=(12, 5))
    plt.bar(monthly["year_month"].astype(str), monthly["unusual_rate"])
    plt.title("Monthly Unusual Observation Rate")
    plt.xlabel("Year-Month")
    plt.ylabel("Unusual Rate (%)")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    monthly_path = OUTPUT_DIR / "monthly_anomaly_rate.png"
    plt.savefig(monthly_path, dpi=300)
    plt.close()

    # Hourly anomaly rate chart
    plt.figure(figsize=(12, 5))
    plt.bar(hourly["hour"], hourly["unusual_rate"])
    plt.title("Hourly Unusual Observation Rate")
    plt.xlabel("Hour of Day")
    plt.ylabel("Unusual Rate (%)")
    plt.xticks(range(24))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    hourly_path = OUTPUT_DIR / "hourly_anomaly_rate.png"
    plt.savefig(hourly_path, dpi=300)
    plt.close()

    print("\nCharts saved successfully:")
    print(monthly_path)
    print(hourly_path)


if __name__ == "__main__":
    main()
