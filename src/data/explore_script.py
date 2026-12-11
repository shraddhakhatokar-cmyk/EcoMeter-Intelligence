from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "household_power_consumption.txt"


def main():
    print("Loading EcoMeter Intelligence dataset...")

    df = pd.read_csv(
        DATA_PATH,
        sep=";",
        na_values="?",
        low_memory=False
    )

    df["timestamp"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    print("\n===== DATASET OVERVIEW =====")
    print("Shape:", df.shape)
    print("Date range:", df["timestamp"].min(), "to", df["timestamp"].max())

    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())

    print("\n===== DUPLICATE TIMESTAMPS =====")
    print(df["timestamp"].duplicated().sum())

    missing = df["Global_active_power"].isna()
    groups = (missing != missing.shift()).cumsum()
    gaps = missing[missing].groupby(groups[missing]).size()

    print("\n===== MISSING DATA BLOCKS =====")
    print("Total blocks:", len(gaps))
    print("Longest gap:", gaps.max(), "minutes")
    print("Shortest gap:", gaps.min(), "minutes")

    print("\nData exploration completed successfully!")


if __name__ == "__main__":
    main()