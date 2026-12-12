
from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "isolation_forest.joblib"

FEATURE_COLUMNS = [
    "Global_active_power",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_24",
    "rolling_mean_24"
]


def load_data(filename):
    return pd.read_csv(
        SPLIT_DIR / filename,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()


def main():
    model = joblib.load(MODEL_PATH)

    train_df = load_data("train.csv")
    val_df = load_data("validation.csv")

    train_scores = model.score_samples(train_df[FEATURE_COLUMNS])
    val_scores = model.score_samples(val_df[FEATURE_COLUMNS])

    threshold = pd.Series(train_scores).quantile(0.05)

    train_rate = (train_scores < threshold).mean() * 100
    val_rate = (val_scores < threshold).mean() * 100

    print("\n--- Threshold Calibration ---")
    print("Training 5th percentile threshold:", round(threshold, 6))
    print(f"Training unusual rate: {train_rate:.2f}%")
    print(f"Validation unusual rate: {val_rate:.2f}%")

    print("\nValidation score range:")
    print("Minimum:", round(val_scores.min(), 6))
    print("Maximum:", round(val_scores.max(), 6))

    print("\nCalibration completed!")


if __name__ == "__main__":
    main()
