
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cleaned_players.csv"
)

TEST_DATA_PATH = (
    PROJECT_ROOT
    / "results"
    / "preprocessed"
    / "testing_data.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "tuned_models_cv"
    / "random_forest_tuned_cv.joblib"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "error_analysis"


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

FEATURES = [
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
    "weight_kg",
]

TARGET = "overall"


# --------------------------------------------------
# MAIN ERROR ANALYSIS
# --------------------------------------------------

def main():

    print("Starting model error analysis...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # LOAD TEST PLAYER IDS
    # --------------------------------------------------

    print("\nLoading testing dataset...")

    test_split = pd.read_csv(
        TEST_DATA_PATH,
        low_memory=False
    )

    if "player_id" not in test_split.columns:
        raise ValueError(
            "player_id is missing from testing dataset."
        )

    test_ids = test_split["player_id"].dropna().unique()

    # --------------------------------------------------
    # LOAD ORIGINAL CLEANED DATASET
    # --------------------------------------------------

    print("Loading cleaned player dataset...")

    raw_df = pd.read_csv(
        RAW_DATA_PATH,
        low_memory=False
    )

    required_columns = FEATURES + [
        TARGET,
        "player_id",
        "player_positions",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in raw_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Select records belonging to test players
    test_df = raw_df[
        raw_df["player_id"].isin(test_ids)
    ].copy()

    print("Testing records loaded:", test_df.shape)

    # --------------------------------------------------
    # DATA CLEANING
    # --------------------------------------------------

    for column in FEATURES + [TARGET]:

        test_df[column] = pd.to_numeric(
            test_df[column],
            errors="coerce"
        )

    test_df = test_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    test_df = test_df.dropna(
        subset=["player_id", TARGET]
    )

    test_df = test_df[
        test_df[TARGET].between(0, 100)
    ].copy()

    if test_df.empty:
        raise ValueError(
            "No valid testing records were found."
        )

    # --------------------------------------------------
    # LOAD FINAL TUNED RANDOM FOREST PIPELINE
    # --------------------------------------------------

    print("\nLoading tuned Random Forest pipeline...")

    pipeline = joblib.load(MODEL_PATH)

    print("Random Forest pipeline loaded successfully.")

    # Prepare model inputs
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # --------------------------------------------------
    # GENERATE PREDICTIONS
    # --------------------------------------------------

    print("\nGenerating predictions...")

    predictions = pipeline.predict(X_test)

    # --------------------------------------------------
    # CREATE PREDICTION RESULTS
    # --------------------------------------------------

    results_df = test_df[
        ["player_id", "player_positions", TARGET]
    ].copy()

    results_df["predicted_overall"] = predictions

    # Residual = Actual - Predicted
    results_df["residual"] = (
        results_df[TARGET]
        - results_df["predicted_overall"]
    )

    results_df["absolute_error"] = (
        results_df["residual"].abs()
    )

    results_df["error_direction"] = np.where(
        results_df["residual"] > 0,
        "Underestimated",
        np.where(
            results_df["residual"] < 0,
            "Overestimated",
            "Exact prediction"
        )
    )

    # Save individual prediction results
    results_df.to_csv(
        OUTPUT_DIR / "prediction_errors.csv",
        index=False
    )

    # --------------------------------------------------
    # OVERALL MODEL ERROR SUMMARY
    # --------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    mean_error = results_df["residual"].mean()

    print("\nOVERALL ERROR ANALYSIS")
    print("=" * 55)

    print(f"Number of test records: {len(results_df)}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")
    print(f"Mean residual: {mean_error:.4f}")

    print("\nPrediction direction:")

    print(
        results_df["error_direction"]
        .value_counts()
        .reindex(
            [
                "Underestimated",
                "Overestimated",
                "Exact prediction",
            ],
            fill_value=0
        )
    )

    # Save prediction direction counts
    direction_counts = (
        results_df["error_direction"]
        .value_counts()
        .rename_axis("Error Direction")
        .reset_index(name="Number of Records")
    )

    direction_counts.to_csv(
        OUTPUT_DIR / "prediction_direction_summary.csv",
        index=False
    )

    # --------------------------------------------------
    # LARGEST PREDICTION ERRORS
    # --------------------------------------------------

    largest_errors = results_df.sort_values(
        by="absolute_error",
        ascending=False
    ).head(20)

    largest_errors.to_csv(
        OUTPUT_DIR / "largest_prediction_errors.csv",
        index=False
    )

    print("\nLARGEST 20 PREDICTION ERRORS")
    print("=" * 65)

    print(
        largest_errors[
            [
                "player_id",
                "player_positions",
                TARGET,
                "predicted_overall",
                "absolute_error",
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------
    # ACTUAL VS PREDICTED CHART
    # --------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.scatter(
        y_test,
        predictions,
        alpha=0.3
    )

    minimum = min(
        y_test.min(),
        predictions.min()
    )

    maximum = max(
        y_test.max(),
        predictions.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.title("Actual vs Predicted Overall Ratings")
    plt.xlabel("Actual Overall Rating")
    plt.ylabel("Predicted Overall Rating")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # RESIDUAL DISTRIBUTION
    # --------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.hist(
        results_df["residual"],
        bins=40,
        edgecolor="black"
    )

    plt.axvline(
        0,
        linestyle="--"
    )

    plt.title("Distribution of Prediction Residuals")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Number of Test Records")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "residual_distribution.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # ERROR BY OVERALL RATING RANGE
    # --------------------------------------------------

    rating_bins = [0, 50, 60, 70, 80, 90, 100]

    rating_labels = [
        "0-50",
        "51-60",
        "61-70",
        "71-80",
        "81-90",
        "91-100",
    ]

    results_df["rating_range"] = pd.cut(
        results_df[TARGET],
        bins=rating_bins,
        labels=rating_labels,
        include_lowest=True
    )

    range_results = (
        results_df
        .dropna(subset=["rating_range"])
        .groupby(
            "rating_range",
            observed=True
        )
        .agg(
            number_of_records=("player_id", "count"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda values: np.sqrt(
                    np.mean(values ** 2)
                )
            ),
            mean_error=("residual", "mean"),
        )
        .reset_index()
    )

    range_results.to_csv(
        OUTPUT_DIR / "error_by_rating_range.csv",
        index=False
    )

    print("\nERROR BY OVERALL RATING RANGE")
    print("=" * 70)

    print(
        range_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------
    # ERROR BY RATING RANGE CHART
    # --------------------------------------------------

    plt.figure(figsize=(9, 5))

    plt.bar(
        range_results["rating_range"].astype(str),
        range_results["MAE"]
    )

    plt.title(
        "Prediction MAE by Actual Overall Rating Range"
    )

    plt.xlabel("Actual Overall Rating Range")
    plt.ylabel("Mean Absolute Error")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "error_by_rating_range.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # COMPLETION
    # --------------------------------------------------

    print("\nGenerated files:")

    print("- prediction_errors.csv")
    print("- prediction_direction_summary.csv")
    print("- largest_prediction_errors.csv")
    print("- error_by_rating_range.csv")
    print("- actual_vs_predicted.png")
    print("- residual_distribution.png")
    print("- error_by_rating_range.png")

    print("\nOutput directory:", OUTPUT_DIR)

    print("\nError analysis completed successfully!")


if __name__ == "__main__":
    main()
