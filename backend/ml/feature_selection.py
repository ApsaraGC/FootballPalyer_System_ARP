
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
    / "feature_selection"
)

TARGET_COLUMN = "overall"


# Candidate FIFA attributes
CANDIDATE_FEATURES = [
    "age",
    "potential",
    "value_eur",
    "wage_eur",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
    "height_cm",
    "weight_kg"
]


def load_dataset():
    """Load the cleaned FIFA player dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(
        DATASET_PATH,
        low_memory=False
    )

    if df.empty:
        raise ValueError("The dataset is empty.")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    return df


def select_available_features(df):
    """Identify available numerical candidate features."""

    available_features = [
        column
        for column in CANDIDATE_FEATURES
        if column in df.columns
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    missing_features = [
        column
        for column in CANDIDATE_FEATURES
        if column not in df.columns
    ]

    print("\n--- FEATURE AVAILABILITY ---")
    print("Available features:", available_features)
    print("Unavailable features:", missing_features)

    return available_features


def analyse_feature_correlations(df, features):
    """Calculate correlations between candidate features and overall."""

    analysis_df = df[features + [TARGET_COLUMN]].copy()

    correlations = (
        analysis_df.corr(numeric_only=True)[TARGET_COLUMN]
        .drop(TARGET_COLUMN)
        .sort_values(ascending=False)
    )

    correlation_report = pd.DataFrame({
        "Feature": correlations.index,
        "Correlation_with_overall": correlations.values
    })

    print("\n--- FEATURE CORRELATIONS WITH OVERALL ---")
    print(correlation_report.to_string(index=False))

    correlation_report.to_csv(
        OUTPUT_DIR / "feature_correlations.csv",
        index=False
    )

    return correlation_report


def plot_feature_correlations(correlation_report):
    """Visualise feature correlations."""

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=correlation_report,
        x="Correlation_with_overall",
        y="Feature"
    )

    plt.title("Correlation of Candidate Features with Overall Rating")
    plt.xlabel("Correlation Coefficient")
    plt.ylabel("Player Attributes")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_correlations.png",
        dpi=300
    )

    plt.close()


def save_candidate_features(features):
    """Save candidate feature names for later research stages."""

    feature_report = pd.DataFrame({
        "Candidate_Feature": features,
        "Target_Column": [TARGET_COLUMN] * len(features)
    })

    feature_report.to_csv(
        OUTPUT_DIR / "candidate_features.csv",
        index=False
    )


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Starting feature selection analysis...")

    df = load_dataset()

    features = select_available_features(df)

    if not features:
        raise ValueError(
            "No suitable numerical candidate features were found."
        )

    correlation_report = analyse_feature_correlations(
        df,
        features
    )

    plot_feature_correlations(correlation_report)

    save_candidate_features(features)

    print("\nFeature selection analysis completed!")
    print("Results saved in:", OUTPUT_DIR)

    print(
        "\nResearch note: Correlation does not establish "
        "causation or prove predictive usefulness."
    )


if __name__ == "__main__":
    main()
