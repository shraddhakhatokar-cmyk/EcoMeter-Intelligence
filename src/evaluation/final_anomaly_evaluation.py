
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


def load_data(filename):
    return pd.read_csv(
        SPLIT_DIR / filename,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()


def main():
    model = joblib.load(MODEL_PATH)

    train_df = load_data("train.csv")
    test_df = load_data("test.csv")

    # Recalculate the same threshold from training data only
    train_scores = model.score_samples(train_df[FEATURE_COLUMNS])
    threshold = pd.Series(train_scores).quantile(0.05)

    # Apply fixed threshold to untouched test data
    test_scores = model.score_samples(test_df[FEATURE_COLUMNS])

    results = test_df.copy()
    results["anomaly_score"] = test_scores
    results["is_unusual"] = test_scores < threshold

    unusual_count = int(results["is_unusual"].sum())
    normal_count = len(results) - unusual_count

    print("\n--- Final Test Anomaly Results ---")
    print("Threshold:", round(threshold, 6))
    print("Total rows:", len(results))
    print("Unusual rows:", unusual_count)
    print("Normal rows:", normal_count)
    print(f"Unusual rate: {results['is_unusual'].mean() * 100:.2f}%")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "final_test_anomaly_results.csv"
    results.to_csv(output_path)

    print("\nResults saved to:", output_path)
    print("Final anomaly evaluation completed!")


if __name__ == "__main__":
    main()
