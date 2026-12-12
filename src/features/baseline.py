
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALIDATION_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
    / "validation.csv"
)


def main():
    print("Loading validation dataset...")

    df = pd.read_csv(
        VALIDATION_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    target = "Global_active_power"

    # Persistence baseline:
    # Predict current hour using previous hour's actual consumption.
    y_actual = df[target]
    y_predicted = df["lag_1"]

    if y_actual.isna().any() or y_predicted.isna().any():
        raise ValueError("Missing values found in validation data.")

    mae = mean_absolute_error(y_actual, y_predicted)

    rmse = np.sqrt(
        mean_squared_error(y_actual, y_predicted)
    )

    print("\n===== PERSISTENCE BASELINE RESULTS =====")
    print("Forecast horizon: 1 hour ahead")
    print("Validation rows:", len(df))
    print(f"MAE: {mae:.4f} kW")
    print(f"RMSE: {rmse:.4f} kW")

    print("\nBaseline evaluation completed successfully!")


if __name__ == "__main__":
    main()
