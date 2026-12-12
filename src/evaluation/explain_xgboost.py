
from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "xgboost_model.joblib"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "explainability"

FEATURE_COLUMNS = [
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "lag_1",
    "lag_24",
    "rolling_mean_24"
]


def main():
    print("Loading XGBoost model and test data...")

    model = joblib.load(MODEL_PATH)

    test_df = pd.read_csv(
        SPLIT_DIR / "test.csv",
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    X_test = test_df[FEATURE_COLUMNS]

    # Use a reproducible sample to keep SHAP computation efficient.
    X_sample = X_test.sample(
        n=min(500, len(X_test)),
        random_state=42
    )

    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating SHAP summary plot...")

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "xgboost_shap_summary.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    print("Generating SHAP feature importance plot...")

    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "xgboost_shap_importance.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close()

    print("\nSHAP explanation completed successfully!")
    print("Plots saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
