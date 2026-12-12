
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

    for name, df in [("TRAINING", train_df), ("VALIDATION", val_df)]:
        X = df[FEATURE_COLUMNS]
        scores = model.decision_function(X)
        predictions = model.predict(X)

        print(f"\n--- {name} DATA ---")
        print("Rows:", len(df))
        print("Unusual rate:", f"{(predictions == -1).mean() * 100:.2f}%")
        print("Score mean:", round(scores.mean(), 5))
        print("Score standard deviation:", round(scores.std(), 5))
        print("Score minimum:", round(scores.min(), 5))
        print("Score maximum:", round(scores.max(), 5))
        print("Score quantiles:")
        print(pd.Series(scores).quantile([0.01, 0.25, 0.50, 0.75, 0.99]))

    print("\nDiagnostic completed.")


if __name__ == "__main__":
    main()
