
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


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


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted)
    }


def main():
    print("Loading untouched test dataset...")

    test_df = pd.read_csv(
        SPLIT_DIR / "test.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET]

    models = {
        "Tuned Random Forest": joblib.load(
            MODEL_DIR / "best_random_forest.joblib"
        ),
        "XGBoost": joblib.load(
            MODEL_DIR / "xgboost_model.joblib"
        )
    }

    comparison = []
    prediction_results = pd.DataFrame(index=test_df.index)
    prediction_results["actual"] = y_test

    print("\nEvaluating models on test data...")

    # Persistence baseline: previous hour's actual consumption
    prediction_results["Persistence Baseline"] = test_df["lag_1"]

    comparison.append({
        "Model": "Persistence Baseline",
        **calculate_metrics(
            y_test,
            prediction_results["Persistence Baseline"]
        )
    })

    for name, model in models.items():
        predictions = model.predict(X_test)

        prediction_results[name] = predictions

        comparison.append({
            "Model": name,
            **calculate_metrics(y_test, predictions)
        })

    results = pd.DataFrame(comparison).set_index("Model")

    print("\n===== FINAL TEST RESULTS =====")
    print(results.round(4))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_DIR / "final_test_metrics.csv")
    prediction_results.to_csv(
        OUTPUT_DIR / "final_test_predictions.csv"
    )

    print("\nTest rows:", len(test_df))
    print("Test period:", test_df.index.min(), "to", test_df.index.max())
    print("\nResults saved in:", OUTPUT_DIR)
    print("Final test evaluation completed!")


if __name__ == "__main__":
    main()
