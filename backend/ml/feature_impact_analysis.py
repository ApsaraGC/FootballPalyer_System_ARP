
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "results" / "preprocessed" / "training_data.csv"
TEST_PATH = PROJECT_ROOT / "results" / "preprocessed" / "testing_data.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "feature_impact"


# --------------------------------------------------
# FEATURE GROUPS
# --------------------------------------------------

FULL_FEATURES = [
    "age", "potential", "value_eur", "wage_eur",
    "pace", "shooting", "passing", "dribbling",
    "defending", "physic", "height_cm", "weight_kg"
]

EXPERIMENTS = {
    "Full Features": FULL_FEATURES,

    "Without Potential": [
        f for f in FULL_FEATURES if f != "potential"
    ],

    "Without Market Value": [
        f for f in FULL_FEATURES if f != "value_eur"
    ],

    "Without Wage": [
        f for f in FULL_FEATURES if f != "wage_eur"
    ],

    "Without All Three": [
        f for f in FULL_FEATURES
        if f not in ["potential", "value_eur", "wage_eur"]
    ],

    "Technical Only": [
        "pace", "shooting", "passing",
        "dribbling", "defending", "physic"
    ],
}

TARGET = "overall"


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def create_model():

    return RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    print("Starting feature impact investigation...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load datasets
    train_df = pd.read_csv(TRAIN_PATH, low_memory=False)
    test_df = pd.read_csv(TEST_PATH, low_memory=False)

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    results = []

    # Train and evaluate each feature experiment
    for experiment_name, features in EXPERIMENTS.items():

        print("\n" + "=" * 60)
        print("Experiment:", experiment_name)
        print("Number of features:", len(features))
        print("=" * 60)

        X_train = train_df[features]
        X_test = test_df[features]

        model = create_model()

        print("Training Random Forest...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")

        results.append({
            "Experiment": experiment_name,
            "Number of Features": len(features),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(results)

    baseline_mae = results_df.loc[
        results_df["Experiment"] == "Full Features",
        "MAE"
    ].iloc[0]

    results_df["MAE Increase vs Full"] = (
        results_df["MAE"] - baseline_mae
    )

    results_df.to_csv(
        OUTPUT_DIR / "feature_impact_comparison.csv",
        index=False
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\nFINAL FEATURE IMPACT COMPARISON")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------
    # MAE COMPARISON CHART
    # --------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.bar(
        results_df["Experiment"],
        results_df["MAE"]
    )

    plt.title("Impact of Feature Removal on Random Forest Performance")
    plt.xlabel("Feature Experiment")
    plt.ylabel("Mean Absolute Error (MAE)")
    plt.xticks(rotation=25, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_impact_mae.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------
    # R2 COMPARISON CHART
    # --------------------------------------------------

    plt.figure(figsize=(11, 6))

    plt.bar(
        results_df["Experiment"],
        results_df["R2"]
    )

    plt.title("R2 Comparison Across Feature Experiments")
    plt.xlabel("Feature Experiment")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=25, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_impact_r2.png",
        dpi=300
    )

    plt.close()

    print("\nResults saved to:", OUTPUT_DIR)
    print("Feature impact investigation completed successfully!")


if __name__ == "__main__":
    main()
