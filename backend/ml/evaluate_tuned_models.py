
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "testing_data.csv"
)

TUNED_MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "tuned_models"
)

ORIGINAL_MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "experiment_a_full"
)

RESULT_DIR = (
    PROJECT_ROOT / "results" / "hyperparameter_tuning"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURES AND TARGET
# --------------------------------------------------

TARGET = "overall"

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
    "weight_kg"
]


# --------------------------------------------------
# MODEL FILES
# --------------------------------------------------

MODELS = {
    "Random Forest": {
        "original": ORIGINAL_MODEL_DIR / "random_forest.joblib",
        "tuned": TUNED_MODEL_DIR / "random_forest_tuned.joblib"
    },

    "XGBoost": {
        "original": ORIGINAL_MODEL_DIR / "xgboost.joblib",
        "tuned": TUNED_MODEL_DIR / "xgboost_tuned.joblib"
    },

    "Neural Network": {
        "original": ORIGINAL_MODEL_DIR / "neural_network.joblib",
        "tuned": TUNED_MODEL_DIR / "neural_network_tuned.joblib"
    }
}


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading untouched testing dataset...")

    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    results = []

    for model_name, paths in MODELS.items():

        for model_type in ["original", "tuned"]:

            model_path = paths[model_type]

            print("\n" + "=" * 55)
            print(f"{model_name} - {model_type.upper()}")
            print("=" * 55)

            if not model_path.exists():
                print("Model file not found:", model_path)
                continue

            model = joblib.load(model_path)

            metrics = evaluate_model(
                model,
                X_test,
                y_test
            )

            print(f"MAE:  {metrics['MAE']:.4f}")
            print(f"RMSE: {metrics['RMSE']:.4f}")
            print(f"R2:   {metrics['R2']:.4f}")

            results.append({
                "Model": model_name,
                "Version": model_type,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"]
            })

    results_df = pd.DataFrame(results)

    output_path = (
        RESULT_DIR / "tuned_model_evaluation.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 55)
    print("FINAL ORIGINAL VS TUNED COMPARISON")
    print("=" * 55)

    print(results_df.to_string(index=False))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
