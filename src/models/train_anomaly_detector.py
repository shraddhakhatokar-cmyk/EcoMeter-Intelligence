

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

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


def load_dataset(filename):
    return pd.read_csv(
        SPLIT_DIR / filename,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()


def main():
    print("Loading training dataset only...")

    train_df = load_dataset("train.csv")
    X_train = train_df[FEATURE_COLUMNS]

    print("Training rows:", len(X_train))
    print("\nTraining Isolation Forest...")

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "isolation_forest.joblib"
    joblib.dump(model, model_path)

    print("\nTraining period:")
    print(train_df.index.min(), "to", train_df.index.max())

    print("\nAnomaly detector trained on training data only.")
    print("Model saved:", model_path)


if __name__ == "__main__":
    main()
