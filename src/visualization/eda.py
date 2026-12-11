from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "household_power_hourly.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "eda"


def load_data():
    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    )
    return df.sort_index()


def plot_hourly_pattern(df):
    hourly_pattern = df.groupby(df.index.hour)[
        "Global_active_power"
    ].mean()

    plt.figure(figsize=(10, 5))
    plt.plot(hourly_pattern.index, hourly_pattern.values, marker="o")
    plt.title("Average Electricity Consumption by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Active Power (kW)")
    plt.xticks(range(24))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "hourly_consumption.png")
    plt.close()


def plot_weekly_pattern(df):
    weekly_pattern = df.groupby(df.index.day_of_week)[
        "Global_active_power"
    ].mean()

    plt.figure(figsize=(9, 5))
    plt.bar(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        weekly_pattern.reindex(range(7)).values
    )
    plt.title("Average Electricity Consumption by Day")
    plt.xlabel("Day of Week")
    plt.ylabel("Average Active Power (kW)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "weekly_consumption.png")
    plt.close()


def plot_monthly_pattern(df):
    monthly_pattern = df["Global_active_power"].resample("MS").mean()

    plt.figure(figsize=(12, 5))
    plt.plot(monthly_pattern.index, monthly_pattern.values, marker=".")
    plt.title("Monthly Average Electricity Consumption")
    plt.xlabel("Month")
    plt.ylabel("Average Active Power (kW)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_consumption.png")
    plt.close()


def plot_missing_data(df):
    missing_per_month = df.isnull().sum(axis=1).resample("MS").sum()

    plt.figure(figsize=(12, 5))
    plt.bar(missing_per_month.index, missing_per_month.values)
    plt.title("Missing Hourly Readings by Month")
    plt.xlabel("Month")
    plt.ylabel("Missing Values")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "missing_data.png")
    plt.close()


def print_numerical_analysis(df):
    power = df["Global_active_power"]

    print("\n===== BASIC STATISTICS =====")
    print("Average active power:", power.mean())
    print("Maximum active power:", power.max())
    print("Minimum active power:", power.min())

    print("\n===== WEEKLY CONSUMPTION =====")

    weekly = df.groupby(df.index.day_of_week)[
        "Global_active_power"
    ].mean()

    weekly.index = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    print(weekly.to_string())

    print("\n===== MONTHLY CONSUMPTION =====")

    monthly = power.resample("MS").mean()
    print(monthly.to_string())

    print("\n===== MISSING DATA ANALYSIS =====")

    missing_rows = power.isna().sum()
    total_rows = len(power)
    missing_percentage = (missing_rows / total_rows) * 100

    print("Missing hourly rows:", missing_rows)
    print(f"Missing percentage: {missing_percentage:.2f}%")

    print("\nMissing values by month:")
    print(power.isna().resample("MS").sum().to_string())


def main():
    print("Loading hourly dataset...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()

    print("Dataset shape:", df.shape)

    print("\nGenerating EDA visualizations...")

    plot_hourly_pattern(df)
    plot_weekly_pattern(df)
    plot_monthly_pattern(df)
    plot_missing_data(df)

    print_numerical_analysis(df)

    print("\nCharts saved in:", OUTPUT_DIR)
    print("EDA completed successfully!")


if __name__ == "__main__":
    main()
