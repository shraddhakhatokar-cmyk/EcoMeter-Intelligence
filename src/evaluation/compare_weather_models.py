
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "weather_experiment"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Global_active_power"

BASE_FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_24",
    "rolling_mean_24",
]

WEATHER_FEATURES = BASE_FEATURES + [
    "temperature_2m",
    "relative_humidity_2m",
]


def evaluate(model, X, y):
    predictions = model.predict(X)

    return {
        "MAE": mean_absolute_error(y, predictions),
        "RMSE": mean_squared_error(y, predictions) ** 0.5,
        "R2": r2_score(y, predictions),
    }


def main():
    print("Loading untouched test dataset...")

    test = pd.read_csv(
        DATA_DIR / "weather_test.csv",
        index_col=0,
        parse_dates=True
    )

    baseline_model = joblib.load(
        MODEL_DIR / "xgboost_model.joblib"
    )

    weather_model = joblib.load(
        MODEL_DIR / "weather_xgboost.joblib"
    )

    y_test = test[TARGET]

    baseline_results = evaluate(
        baseline_model,
        test[BASE_FEATURES],
        y_test
    )

    weather_results = evaluate(
        weather_model,
        test[WEATHER_FEATURES],
        y_test
    )

    comparison = pd.DataFrame(
        [
            {"Model": "XGBoost without weather", **baseline_results},
            {"Model": "XGBoost with weather", **weather_results},
        ]
    )

    print("\nFinal Test Comparison")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        OUTPUT_DIR / "weather_model_test_comparison.csv",
        index=False
    )

    print("\nComparison saved successfully.")


if __name__ == "__main__":
    main()
