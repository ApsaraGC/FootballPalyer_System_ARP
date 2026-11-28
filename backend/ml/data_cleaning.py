
from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "dataset" / "raw" / "male_players.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "cleaned_players.csv"


def load_dataset():
    """Load the original FIFA player dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    print("Loading FIFA player dataset...")

    df = pd.read_csv(RAW_DATA_PATH, low_memory=False)

    print(f"Original dataset shape: {df.shape}")

    return df


def inspect_dataset(df):
    """Display basic information about the dataset."""

    print("\n--- DATASET INFORMATION ---")
    print(df.info())

    print("\n--- FIRST FIVE RECORDS ---")
    print(df.head())

    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum().sort_values(ascending=False))

    print("\n--- DUPLICATE RECORDS ---")
    print(df.duplicated().sum())

    print("\n--- NUMERICAL SUMMARY ---")
    print(df.describe())


def clean_dataset(df):
    """Perform initial data cleaning."""

    print("\nStarting data cleaning...")

    # Remove duplicate records
    df = df.drop_duplicates().copy()

    # Remove records without a player ID, if the column exists
    if "player_id" in df.columns:
        df = df.dropna(subset=["player_id"])

    # Remove records without a player name, if available
    if "short_name" in df.columns:
        df = df.dropna(subset=["short_name"])

    # Remove records without the target rating
    if "overall" in df.columns:
        df = df.dropna(subset=["overall"])

    # Convert numeric columns safely
    for column in df.columns:
        if column in ["player_id", "overall", "age"]:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    # Remove rows with invalid overall ratings
    if "overall" in df.columns:
        df = df[df["overall"].between(0, 100)]

    print(f"\nCleaned dataset shape: {df.shape}")

    return df


def save_dataset(df):
    """Save cleaned dataset separately."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"\nCleaned dataset saved to: {OUTPUT_PATH}")


def main():

    df = load_dataset()

    inspect_dataset(df)

    cleaned_df = clean_dataset(df)

    print("\n--- CLEANED DATASET MISSING VALUES ---")
    print(cleaned_df.isnull().sum().sort_values(ascending=False))

    save_dataset(cleaned_df)

    print("\nData cleaning completed successfully!")


if __name__ == "__main__":
    main()
