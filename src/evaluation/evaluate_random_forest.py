
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "best_random_forest.joblib"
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
    print("Loading tuned model and validation data...")

    model = joblib.load(MODEL_PATH)

    validation_df = pd.read_csv(
        SPLIT_DIR / "validation.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    X_validation = validation_df[FEATURE_COLUMNS]
    y_actual = validation_df[TARGET]

    print("Generating predictions...")
    y_predicted = model.predict(X_validation)

    mae = mean_absolute_error(y_actual, y_predicted)
    rmse = np.sqrt(mean_squared_error(y_actual, y_predicted))
    r2 = r2_score(y_actual, y_predicted)

    print("\n===== MODEL EVALUATION =====")
    print(f"MAE:  {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")
    print(f"R²:   {r2:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save actual and predicted values
    results = pd.DataFrame({
        "actual": y_actual,
        "predicted": y_predicted
    })

    results["residual"] = (
        results["actual"] - results["predicted"]
    )

    results.to_csv(OUTPUT_DIR / "random_forest_predictions.csv")

    # Plot actual vs predicted values for a sample period
    sample = results.iloc[:168]

    plt.figure(figsize=(14, 5))
    plt.plot(sample.index, sample["actual"], label="Actual")
    plt.plot(sample.index, sample["predicted"], label="Predicted")
    plt.title("Actual vs Predicted Energy Consumption (First 7 Days)")
    plt.xlabel("Timestamp")
    plt.ylabel("Global Active Power (kW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Residual distribution
    plt.figure(figsize=(10, 5))
    plt.hist(results["residual"], bins=50)
    plt.title("Random Forest Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted) in kW")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "residual_distribution.png", dpi=150)
    plt.close()

    print("\nEvaluation files saved in:", OUTPUT_DIR)
    print("Model evaluation completed successfully!")


if __name__ == "__main__":
    main()
