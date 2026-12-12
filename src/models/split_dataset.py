
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training_dataset.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "splits"
)


def main():
    print("Loading training dataset...")

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    ).sort_index()

    total_rows = len(df)

    print("Total rows:", total_rows)

    # Chronological 70/15/15 split
    train_end = int(total_rows * 0.70)
    validation_end = int(total_rows * 0.85)

    train_df = df.iloc[:train_end].copy()
    validation_df = df.iloc[train_end:validation_end].copy()
    test_df = df.iloc[validation_end:].copy()

    print("\n===== DATASET SPLIT SUMMARY =====")
    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Testing rows:", len(test_df))

    print("\n===== DATE RANGES =====")

    print(
        "Training:",
        train_df.index.min(),
        "to",
        train_df.index.max()
    )

    print(
        "Validation:",
        validation_df.index.min(),
        "to",
        validation_df.index.max()
    )

    print(
        "Testing:",
        test_df.index.min(),
        "to",
        test_df.index.max()
    )

    print("\n===== VALIDATION CHECKS =====")

    assert len(train_df) + len(validation_df) + len(test_df) == total_rows

    assert train_df.index.max() < validation_df.index.min()
    assert validation_df.index.max() < test_df.index.min()

    assert not train_df.isnull().any().any()
    assert not validation_df.isnull().any().any()
    assert not test_df.isnull().any().any()

    print("PASS: All rows accounted for.")
    print("PASS: No timestamp overlap.")
    print("PASS: Chronological order preserved.")
    print("PASS: No missing values.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / "train.csv")
    validation_df.to_csv(OUTPUT_DIR / "validation.csv")
    test_df.to_csv(OUTPUT_DIR / "test.csv")

    print("\nDatasets saved in:", OUTPUT_DIR)
    print("Chronological splitting completed successfully!")


if __name__ == "__main__":
    main()
