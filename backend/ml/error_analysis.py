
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

TEST_DATA_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "testing_data.csv"
)

MODEL_PATH = (
    PROJECT_ROOT / "saved_models"
    / "experiment_a_full"
    / "random_forest.joblib"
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

    # Load testing dataset
    test_df = pd.read_csv(TEST_DATA_PATH, low_memory=False)

    print("Testing dataset shape:", test_df.shape)

    # Validate required columns
    required_columns = FEATURES + [
        TARGET,
        "player_id",
        "player_positions",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in test_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Prepare model inputs
    X_test = test_df[FEATURES]

    y_test = pd.to_numeric(
        test_df[TARGET],
        errors="coerce"
    )

    if X_test.isna().any().any() or y_test.isna().any():
        raise ValueError(
            "Missing values found in model inputs or target."
        )

    # Load trained Random Forest model
    print("Loading Experiment A Random Forest model...")

    model = joblib.load(MODEL_PATH)

    # Generate predictions
    print("Generating predictions...")

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # CREATE PREDICTION RESULTS
    # --------------------------------------------------

    results_df = test_df[
        ["player_id", "player_positions", TARGET]
    ].copy()

    results_df["predicted_overall"] = predictions

    # Residual = Actual - Predicted
    results_df["residual"] = (
        results_df[TARGET] - results_df["predicted_overall"]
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

    # Save all individual prediction results
    results_df.to_csv(
        OUTPUT_DIR / "prediction_errors.csv",
        index=False
    )

    # --------------------------------------------------
    # OVERALL MODEL ERROR SUMMARY
    # --------------------------------------------------

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    mean_error = results_df["residual"].mean()

    print("\nOVERALL ERROR ANALYSIS")
    print("=" * 55)

    print(f"Number of test records: {len(results_df)}")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")
    print(f"Mean residual: {mean_error:.4f}")

    print("\nPrediction direction:")
    print(results_df["error_direction"].value_counts())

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
    print("=" * 55)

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

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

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
        .groupby("rating_range", observed=True)
        .agg(
            number_of_records=("player_id", "count"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda values: np.sqrt(np.mean(values ** 2))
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
    print("=" * 65)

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

    plt.title("Prediction MAE by Actual Overall Rating Range")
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

    print("\nSaved error analysis files to:")
    print(OUTPUT_DIR)

    print("\nError analysis completed successfully!")


if __name__ == "__main__":
    main()
