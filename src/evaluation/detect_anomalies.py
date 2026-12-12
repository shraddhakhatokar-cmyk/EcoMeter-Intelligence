


from pathlib import Path
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "isolation_forest.joblib"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "anomalies"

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


def main():
    model = joblib.load(MODEL_PATH)

    train_df = pd.read_csv(
        SPLIT_DIR / "train.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    val_df = pd.read_csv(
        SPLIT_DIR / "validation.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    # Threshold learned only from training scores
    train_scores = model.score_samples(train_df[FEATURE_COLUMNS])
    threshold = pd.Series(train_scores).quantile(0.05)

    # Apply the same threshold to validation
    val_scores = model.score_samples(val_df[FEATURE_COLUMNS])

    results = val_df.copy()
    results["anomaly_score"] = val_scores
    results["is_unusual"] = val_scores < threshold

    unusual_count = int(results["is_unusual"].sum())
    normal_count = len(results) - unusual_count

    print("\n--- Calibrated Validation Results ---")
    print("Threshold:", round(threshold, 6))
    print("Total rows:", len(results))
    print("Unusual rows:", unusual_count)
    print("Normal rows:", normal_count)
    print(f"Unusual rate: {results['is_unusual'].mean() * 100:.2f}%")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "validation_anomaly_results.csv"
    results.to_csv(output_path)

    print("\nResults saved to:", output_path)
    print("Calibrated validation detection completed!")


if __name__ == "__main__":
    main()
