
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_24",
    "rolling_mean_24"
]

TARGET = "Global_active_power"


def load_dataset(filename):
    return pd.read_csv(
        SPLIT_DIR / filename,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()


def main():
    print("Loading training and validation datasets...")

    train_df = load_dataset("train.csv")
    validation_df = load_dataset("validation.csv")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET]

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df[TARGET]

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_validation))

    print("\nTraining Random Forest model...")

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Model training completed.")

    print("\nEvaluating on validation data...")

    predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_validation, predictions)
    )

    print("\n===== RANDOM FOREST RESULTS =====")
    print(f"MAE: {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")

    print("\n===== FEATURE IMPORTANCE =====")

    importance = pd.Series(
        model.feature_importances_,
        index=FEATURE_COLUMNS
    ).sort_values(ascending=False)

    print(importance.to_string())

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "random_forest.joblib"
    joblib.dump(model, model_path)

    print("\nModel saved to:", model_path)
    print("Random Forest training completed successfully!")


if __name__ == "__main__":
    main()
