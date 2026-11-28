
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cleaned_players.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "data_analysis"
)

CHART_DIR = OUTPUT_DIR / "charts"


def load_dataset():
    """Load the cleaned FIFA dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH, low_memory=False)

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def analyse_overall_rating(df):
    """Analyse the distribution of overall player ratings."""

    if "overall" not in df.columns:
        print("Overall column not found.")
        return

    print("\n--- OVERALL RATING STATISTICS ---")
    print(df["overall"].describe())

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df["overall"].dropna(),
        bins=20,
        kde=True
    )

    plt.title("Distribution of FIFA Player Overall Ratings")
    plt.xlabel("Overall Rating")
    plt.ylabel("Number of Players")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "overall_rating_distribution.png",
        dpi=300
    )

    plt.close()


def analyse_player_age(df):
    """Analyse the age distribution of players."""

    if "age" not in df.columns:
        print("Age column not found.")
        return

    print("\n--- PLAYER AGE STATISTICS ---")
    print(df["age"].describe())

    plt.figure(figsize=(10, 6))

    sns.histplot(
        df["age"].dropna(),
        bins=20,
        kde=True
    )

    plt.title("Distribution of Player Ages")
    plt.xlabel("Age")
    plt.ylabel("Number of Players")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "player_age_distribution.png",
        dpi=300
    )

    plt.close()


def analyse_player_positions(df):
    """Analyse the most common player positions."""

    if "player_positions" not in df.columns:
        print("Player positions column not found.")
        return

    positions = (
        df["player_positions"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )

    position_counts = positions.value_counts().head(15)

    print("\n--- TOP 15 PLAYER POSITIONS ---")
    print(position_counts)

    plt.figure(figsize=(12, 7))

    sns.barplot(
        x=position_counts.values,
        y=position_counts.index
    )

    plt.title("Top 15 Player Positions")
    plt.xlabel("Number of Players")
    plt.ylabel("Position")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "player_positions_distribution.png",
        dpi=300
    )

    plt.close()


def analyse_numeric_correlations(df):
    """Explore correlations between numerical player attributes."""

    selected_columns = [
        "overall",
        "potential",
        "age",
        "value_eur",
        "wage_eur",
        "pace",
        "shooting",
        "passing",
        "dribbling",
        "defending",
        "physic"
    ]

    available_columns = [
        column
        for column in selected_columns
        if column in df.columns
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    if len(available_columns) < 2:
        print("Not enough numerical columns for correlation analysis.")
        return

    correlation = df[available_columns].corr()

    print("\n--- NUMERICAL ATTRIBUTE CORRELATIONS ---")
    print(correlation.round(2))

    correlation.to_csv(
        OUTPUT_DIR / "numeric_correlations.csv"
    )

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Correlation Between FIFA Player Attributes")
    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "player_attribute_correlation.png",
        dpi=300
    )

    plt.close()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting Exploratory Data Analysis...")

    df = load_dataset()

    print("\nDataset shape:", df.shape)

    analyse_overall_rating(df)
    analyse_player_age(df)
    analyse_player_positions(df)
    analyse_numeric_correlations(df)

    print("\nExploratory Data Analysis completed!")
    print("Analysis reports saved in:", OUTPUT_DIR)
    print("Charts saved in:", CHART_DIR)


if __name__ == "__main__":
    main()
