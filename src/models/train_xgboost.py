
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
RESULT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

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
    print("Loading datasets...")

    train_df = load_dataset("train.csv")
    validation_df = load_dataset("validation.csv")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET]

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df[TARGET]

    print("Training XGBoost model...")

    model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="mae",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Generating validation predictions...")
    predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)
    rmse = np.sqrt(mean_squared_error(y_validation, predictions))
    r2 = r2_score(y_validation, predictions)

    print("\n===== XGBOOST RESULTS =====")
    print(f"MAE:  {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")
    print(f"R²:   {r2:.4f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_DIR / "xgboost_model.joblib")

    results = pd.DataFrame({
        "actual": y_validation,
        "predicted": predictions
    })

    results["residual"] = results["actual"] - results["predicted"]

    results.to_csv(RESULT_DIR / "xgboost_predictions.csv")

    print("\nModel saved successfully.")
    print("XGBoost training completed!")


if __name__ == "__main__":
    main()
