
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

RAW_DATA_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "cleaned_players.csv"
)

TEST_SPLIT_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "testing_data.csv"
)

ORIGINAL_MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "experiment_a_full"
)

OLD_TUNED_MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "tuned_models"
)

NEW_TUNED_MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "tuned_models_cv"
)

RESULT_DIR = (
    PROJECT_ROOT / "results" / "hyperparameter_tuning_cv"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# FEATURES AND TARGET
# --------------------------------------------------

TARGET = "overall"
GROUP_COLUMN = "player_id"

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
        "previous_tuned": OLD_TUNED_MODEL_DIR / "random_forest_tuned.joblib",
        "new_tuned": NEW_TUNED_MODEL_DIR / "random_forest_tuned_cv.joblib"
    },

    "XGBoost": {
        "original": ORIGINAL_MODEL_DIR / "xgboost.joblib",
        "previous_tuned": OLD_TUNED_MODEL_DIR / "xgboost_tuned.joblib",
        "new_tuned": NEW_TUNED_MODEL_DIR / "xgboost_tuned_cv.joblib"
    },

    "Neural Network": {
        "original": ORIGINAL_MODEL_DIR / "neural_network.joblib",
        "previous_tuned": OLD_TUNED_MODEL_DIR / "neural_network_tuned.joblib",
        "new_tuned": NEW_TUNED_MODEL_DIR / "neural_network_tuned_cv.joblib"
    }
}


# --------------------------------------------------
# LOAD RAW TEST DATA
# --------------------------------------------------


def load_test_data():

    print("Loading test datasets...")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(RAW_DATA_PATH)

    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(TEST_SPLIT_PATH)

    raw_df = pd.read_csv(RAW_DATA_PATH)
    processed_df = pd.read_csv(TEST_SPLIT_PATH)

    required_columns = FEATURES + [
        TARGET,
        GROUP_COLUMN
    ]

    missing = [
        column for column in required_columns
        if column not in raw_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in raw dataset: {missing}"
        )

    if GROUP_COLUMN not in processed_df.columns:
        raise ValueError(
            "player_id is missing from testing_data.csv"
        )

    # Get test player IDs.
    raw_df[GROUP_COLUMN] = pd.to_numeric(
        raw_df[GROUP_COLUMN],
        errors="coerce"
    )

    processed_df[GROUP_COLUMN] = pd.to_numeric(
        processed_df[GROUP_COLUMN],
        errors="coerce"
    )

    test_player_ids = set(
        processed_df[GROUP_COLUMN].dropna().unique()
    )

    # Prepare raw test data for new pipeline models.
    raw_test = raw_df[
        raw_df[GROUP_COLUMN].isin(test_player_ids)
    ].copy()

    raw_test[TARGET] = pd.to_numeric(
        raw_test[TARGET],
        errors="coerce"
    )

    raw_test = raw_test.dropna(
        subset=[TARGET, GROUP_COLUMN]
    )

    raw_test = raw_test[
        raw_test[TARGET].between(0, 100)
    ].copy()

    for column in FEATURES:
        raw_test[column] = pd.to_numeric(
            raw_test[column],
            errors="coerce"
        )

    raw_test[FEATURES] = raw_test[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_raw = raw_test[FEATURES]
    y_raw = raw_test[TARGET]

    # Prepare already-preprocessed test data for old models.
    processed_df[TARGET] = pd.to_numeric(
        processed_df[TARGET],
        errors="coerce"
    )

    processed_df = processed_df.dropna(
        subset=[TARGET, GROUP_COLUMN]
    )

    X_processed = processed_df[FEATURES]
    y_processed = processed_df[TARGET]

    # Check that both datasets represent the same test records.
    if len(X_raw) != len(X_processed):
        raise ValueError(
            "Raw and processed test datasets have different "
            f"record counts: {len(X_raw)} vs {len(X_processed)}"
        )

    if not np.allclose(
        y_raw.to_numpy(),
        y_processed.to_numpy()
    ):
        raise ValueError(
            "Raw and processed test targets are not aligned. "
            "Check the test split before evaluation."
        )

    print("Test records:", len(X_raw))
    print("Unique test players:", raw_test[GROUP_COLUMN].nunique())
    print("Raw and processed test targets are aligned.")

    return X_raw, X_processed, y_raw


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    X_raw, X_processed, y_test = load_test_data()
    results = []

    for model_name, paths in MODELS.items():

        for model_type, model_path in paths.items():

            print("\n" + "=" * 60)
            print(f"{model_name} - {model_type.upper()}")
            print("=" * 60)

            if not model_path.exists():
                print("Model file not found:", model_path)
                continue

            model = joblib.load(model_path)

            if model_type == "new_tuned":
               X_test = X_raw
            else:
               X_test = X_processed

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

    if not results:
        raise RuntimeError("No models were successfully evaluated.")

    results_df = pd.DataFrame(results)

    output_path = (
        RESULT_DIR / "tuned_model_evaluation.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("ORIGINAL AND TUNED MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df.sort_values(
            by="MAE"
        ).to_string(index=False)
    )

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
