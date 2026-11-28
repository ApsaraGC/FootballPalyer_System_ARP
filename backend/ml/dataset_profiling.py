
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "cleaned_players.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "data_analysis"


def main():

    print("Loading cleaned FIFA dataset...")

    df = pd.read_csv(INPUT_PATH, low_memory=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Dataset overview
    print("\n--- DATASET OVERVIEW ---")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])
    print("Memory usage (MB):", round(
        df.memory_usage(deep=True).sum() / (1024 ** 2), 2
    ))

    # 2. Column names and data types
    print("\n--- COLUMN NAMES AND DATA TYPES ---")
    column_info = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2)
    })

    print(column_info.to_string(index=False))

    column_info.to_csv(
        OUTPUT_DIR / "column_information.csv",
        index=False
    )

    # 3. Missing value analysis
    print("\n--- TOP 20 COLUMNS WITH MISSING VALUES ---")

    missing = pd.DataFrame({
        "Missing Values": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    missing = missing.sort_values(
        by="Missing Percentage",
        ascending=False
    )

    print(missing.head(20).to_string())

    missing.to_csv(OUTPUT_DIR / "missing_values.csv")

    # 4. Important research columns
    important_columns = [
        "player_id",
        "short_name",
        "player_positions",
        "overall",
        "potential",
        "age",
        "value_eur",
        "wage_eur",
        "club_name",
        "nationality_name"
    ]

    print("\n--- IMPORTANT RESEARCH COLUMNS ---")

    for column in important_columns:
        if column in df.columns:
            print(
                f"{column}: "
                f"{df[column].isnull().sum()} missing values"
            )
        else:
            print(f"{column}: NOT FOUND")

    # 5. Overall rating analysis
    if "overall" in df.columns:

        print("\n--- OVERALL RATING DISTRIBUTION ---")
        print(df["overall"].describe())

        print("\nRating frequency:")
        print(df["overall"].value_counts().sort_index())

    # 6. Player position analysis
    if "player_positions" in df.columns:

        print("\n--- TOP 20 PLAYER POSITIONS ---")
        print(df["player_positions"].value_counts().head(20))

    # 7. Duplicate check
    print("\n--- DUPLICATE CHECK ---")
    print("Duplicate records:", df.duplicated().sum())

    print("\nDataset profiling completed!")

    print("Reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
