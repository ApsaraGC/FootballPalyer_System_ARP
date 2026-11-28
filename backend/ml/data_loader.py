
from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cleaned_players.csv"
)


def load_dataset():
    """Load the cleaned FIFA player dataset."""

    print("Loading cleaned FIFA player dataset...")

    # Check whether the dataset exists
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    # Load dataset
    df = pd.read_csv(
        DATASET_PATH,
        low_memory=False
    )

    # Check whether dataset is empty
    if df.empty:
        raise ValueError(
            "The dataset is empty. Please check the CSV file."
        )

    print("\nDataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of players: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")

    return df


def validate_dataset(df):
    """Validate important columns required for the research."""

    print("\n--- DATASET VALIDATION ---")

    required_columns = [
        "player_id",
        "short_name",
        "player_positions",
        "overall"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    print("Required research columns are available.")

    # Check missing target values
    missing_target = df["overall"].isnull().sum()

    print(f"Missing overall ratings: {missing_target}")

    if missing_target > 0:
        raise ValueError(
            "The target column 'overall' contains missing values."
        )

    # Check target data type
    if not pd.api.types.is_numeric_dtype(df["overall"]):
        raise TypeError(
            "The overall column must contain numeric values."
        )

    # Check target rating range
    invalid_ratings = (
        ~df["overall"].between(0, 100)
    ).sum()

    if invalid_ratings > 0:
        raise ValueError(
            f"Found {invalid_ratings} invalid overall ratings."
        )

    print("Overall ratings are valid.")
    print("Dataset validation completed successfully!")

    return True


def main():

    df = load_dataset()

    validate_dataset(df)

    print("\n--- DATASET PREVIEW ---")
    print(df.head())

    print("\nData loading process completed!")


if __name__ == "__main__":
    main()
