
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "results/preprocessed/training_data.csv"
TEST_PATH = PROJECT_ROOT / "results/preprocessed/testing_data.csv"

OUTPUT_DIR = PROJECT_ROOT / "results/feature_leakage"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TARGET = "overall"

FULL_FEATURES = [
    "age", "potential", "value_eur", "wage_eur",
    "pace", "shooting", "passing", "dribbling",
    "defending", "physic", "height_cm", "weight_kg"
]

REDUCED_FEATURES = [
    "age", "pace", "shooting", "passing",
    "dribbling", "defending", "physic",
    "height_cm", "weight_kg"
]

TECHNICAL_FEATURES = [
    "pace", "shooting", "passing",
    "dribbling", "defending", "physic"
]


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def evaluate_features(name, features, train_df, test_df):

    print("\n" + "=" * 55)
    print("Experiment:", name)
    print("Number of features:", len(features))
    print("=" * 55)

    X_train = train_df[features]
    y_train = train_df[TARGET]

    X_test = test_df[features]
    y_test = test_df[TARGET]

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Experiment": name,
        "Number_of_Features": len(features),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Starting feature leakage investigation...")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    experiments = {
        "Full Features": FULL_FEATURES,
        "Reduced Features": REDUCED_FEATURES,
        "Technical Only": TECHNICAL_FEATURES
    }

    results = []

    for name, features in experiments.items():

        results.append(
            evaluate_features(
                name,
                features,
                train_df,
                test_df
            )
        )

    results_df = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR / "feature_leakage_comparison.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 55)
    print("FEATURE LEAKAGE INVESTIGATION SUMMARY")
    print("=" * 55)

    print(results_df.to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
