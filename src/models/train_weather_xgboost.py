
from pathlib import Path
import pandas as pd
import joblib

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "weather_experiment"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
RESULT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Global_active_power"

FEATURES = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_24",
    "rolling_mean_24",
    "temperature_2m",
    "relative_humidity_2m",
]


def main():
    print("Loading weather experiment datasets...")

    train = pd.read_csv(DATA_DIR / "weather_train.csv", index_col=0, parse_dates=True)
    validation = pd.read_csv(DATA_DIR / "weather_validation.csv", index_col=0, parse_dates=True)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    print("Training XGBoost with weather features...")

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

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = mean_squared_error(y_val, predictions) ** 0.5
    r2 = r2_score(y_val, predictions)

    print("\nWeather XGBoost validation results")
    print(f"MAE:  {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")
    print(f"R2:   {r2:.4f}")

    joblib.dump(model, MODEL_DIR / "weather_xgboost.joblib")

    results = pd.DataFrame({
        "timestamp": validation.index,
        "actual": y_val.values,
        "predicted": predictions
    })

    results.to_csv(
        RESULT_DIR / "weather_xgboost_validation_predictions.csv",
        index=False
    )

    print("\nModel and predictions saved successfully.")


if __name__ == "__main__":
    main()
