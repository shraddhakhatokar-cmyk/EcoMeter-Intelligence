
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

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


def main():
    print("Loading validation data and trained models...")

    validation_df = pd.read_csv(
        SPLIT_DIR / "validation.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    X = validation_df[FEATURE_COLUMNS]
    y = validation_df[TARGET]

    models = {
        "Tuned Random Forest": joblib.load(
            MODEL_DIR / "best_random_forest.joblib"
        ),
        "XGBoost": joblib.load(
            MODEL_DIR / "xgboost_model.joblib"
        )
    }

    comparison = []

    for name, model in models.items():
        predictions = model.predict(X)

        comparison.append({
            "Model": name,
            "MAE": mean_absolute_error(y, predictions),
            "RMSE": np.sqrt(mean_squared_error(y, predictions)),
            "R2": r2_score(y, predictions)
        })

    results = pd.DataFrame(comparison).set_index("Model")

    print("\n===== MODEL COMPARISON =====")
    print(results.round(4))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_DIR / "model_comparison.csv")

    print("\nComparison report saved successfully.")
    print("Model comparison completed!")


if __name__ == "__main__":
    main()
