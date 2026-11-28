
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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

OUTPUT_DIR = PROJECT_ROOT / "results" / "position_analysis"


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
# POSITION CLASSIFICATION
# Uses the first-listed (primary) position
# --------------------------------------------------

POSITION_GROUPS = {
    "Goalkeeper": ["GK"],
    "Defender": ["CB", "LB", "RB", "LWB", "RWB"],
    "Midfielder": [
        "CDM", "CM", "CAM", "LM", "RM",
        "LCM", "RCM", "LDM", "RDM", "LAM", "RAM"
    ],
    "Forward": ["ST", "CF", "LW", "RW", "LF", "RF", "LS", "RS"],
}


def classify_position(position_string):

    if pd.isna(position_string):
        return "Unknown"

    primary_position = str(position_string).split(",")[0].strip().upper()

    for group, positions in POSITION_GROUPS.items():
        if primary_position in positions:
            return group

    return "Unknown"


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("Starting position-based model evaluation...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load testing data
    test_df = pd.read_csv(TEST_DATA_PATH, low_memory=False)

    print("Testing dataset loaded:", test_df.shape)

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

    # Load trained Random Forest model
    model = joblib.load(MODEL_PATH)

    # Prepare model inputs
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # Generate predictions
    print("Generating predictions...")

    predictions = model.predict(X_test)

    # Create evaluation dataset
    evaluation_df = test_df[
        ["player_id", "player_positions", TARGET]
    ].copy()

    evaluation_df["predicted_overall"] = predictions

    evaluation_df["position_group"] = (
        evaluation_df["player_positions"]
        .apply(classify_position)
    )

    evaluation_df["absolute_error"] = (
        evaluation_df[TARGET]
        - evaluation_df["predicted_overall"]
    ).abs()

    # Save individual predictions
    evaluation_df.to_csv(
        OUTPUT_DIR / "position_predictions.csv",
        index=False
    )

    # Calculate metrics for each position group
    results = []

    for group in [
        "Forward",
        "Midfielder",
        "Defender",
        "Goalkeeper",
        "Unknown",
    ]:

        group_df = evaluation_df[
            evaluation_df["position_group"] == group
        ]

        if group_df.empty:
            continue

        actual = group_df[TARGET]
        predicted = group_df["predicted_overall"]

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        results.append({
            "Position Group": group,
            "Number of Players": len(group_df),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

    results_df = pd.DataFrame(results)

    # Save metrics
    results_df.to_csv(
        OUTPUT_DIR / "position_performance_metrics.csv",
        index=False
    )

    # Display results
    print("\nPOSITION-BASED MODEL PERFORMANCE")
    print("=" * 65)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Plot MAE comparison
    chart_df = results_df[
        results_df["Position Group"] != "Unknown"
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(
        chart_df["Position Group"],
        chart_df["MAE"]
    )

    plt.title("Random Forest Prediction Error by Player Position")
    plt.xlabel("Player Position Group")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "position_mae_comparison.png",
        dpi=300
    )

    plt.close()

    print("\nSaved results to:", OUTPUT_DIR)
    print("Position-based evaluation completed successfully!")


if __name__ == "__main__":
    main()
