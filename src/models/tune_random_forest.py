
from pathlib import Path
from itertools import product

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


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
    print("Loading training and validation datasets...")

    train_df = load_dataset("train.csv")
    validation_df = load_dataset("validation.csv")

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET]

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df[TARGET]

    # Test data is intentionally not loaded or used.
    configurations = list(product(
        [100, 200],
        [15, None],
        [2, 5]
    ))

    results = []
    best_model = None
    best_mae = float("inf")
    best_config = None

    print("\nTesting", len(configurations), "configurations...")

    for number, (trees, depth, leaf_size) in enumerate(
        configurations, start=1
    ):
        print(f"\nConfiguration {number}/{len(configurations)}")

        model = RandomForestRegressor(
            n_estimators=trees,
            max_depth=depth,
            min_samples_leaf=leaf_size,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        mae = mean_absolute_error(y_validation, predictions)
        rmse = np.sqrt(
            mean_squared_error(y_validation, predictions)
        )

        config = {
            "n_estimators": trees,
            "max_depth": depth,
            "min_samples_leaf": leaf_size
        }

        results.append({
            **config,
            "MAE": mae,
            "RMSE": rmse
        })

        print(f"MAE: {mae:.4f} kW")
        print(f"RMSE: {rmse:.4f} kW")

        if mae < best_mae:
            best_mae = mae
            best_config = config
            best_model = model

    results_df = pd.DataFrame(results).sort_values("MAE")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        RESULT_DIR / "random_forest_tuning_results.csv",
        index=False
    )

    joblib.dump(
        best_model,
        MODEL_DIR / "best_random_forest.joblib"
    )

    print("\n===== TUNING SUMMARY =====")
    print(results_df.to_string(index=False))

    print("\nBest configuration:", best_config)
    print(f"Best validation MAE: {best_mae:.4f} kW")

    print("\nBest model saved successfully.")
    print("Random Forest tuning completed!")


if __name__ == "__main__":
    main()
