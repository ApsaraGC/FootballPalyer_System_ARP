
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = PROJECT_ROOT / "results" / "preprocessed" / "training_data.csv"
TEST_PATH = PROJECT_ROOT / "results" / "preprocessed" / "testing_data.csv"

MODEL_DIR = PROJECT_ROOT / "saved_models"
RESULT_DIR = PROJECT_ROOT / "results" / "model_comparison"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TARGET AND EXPERIMENT CONFIGURATION
# --------------------------------------------------

TARGET_COLUMN = "overall"

FULL_FEATURES = [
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

REDUCED_FEATURES = [
    "age",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
    "height_cm",
    "weight_kg"
]
TECHNICAL_FEATURES = [
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic"
]

# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def create_models():

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0
        ),

        "Neural Network": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=42
        )
    }

    return models


# --------------------------------------------------
# MODEL EVALUATION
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
# TRAINING FUNCTION
# --------------------------------------------------

def train_experiment(
    experiment_name,
    features,
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 60)
    print(f"STARTING {experiment_name}")
    print("=" * 60)

    results = []

    experiment_model_dir = MODEL_DIR / experiment_name.lower().replace(" ", "_")
    experiment_model_dir.mkdir(parents=True, exist_ok=True)

    available_features = [
        feature for feature in features
        if feature in X_train.columns
    ]

    missing_features = [
        feature for feature in features
        if feature not in X_train.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X_train_exp = X_train[available_features]
    X_test_exp = X_test[available_features]

    models = create_models()

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(
            X_train_exp,
            y_train
        )

        metrics = evaluate_model(
            model,
            X_test_exp,
            y_test
        )

        print(f"{model_name} results:")
        print(f"MAE:  {metrics['MAE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"R2:   {metrics['R2']:.4f}")

        model_filename = (
            model_name.lower().replace(" ", "_")
            + ".joblib"
        )

        model_path = experiment_model_dir / model_filename

        joblib.dump(
            model,
            model_path
        )

        results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "Features": len(available_features),
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],
            "Model_Path": str(model_path.relative_to(PROJECT_ROOT))
        })

    return results


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Loading preprocessed training and testing data...")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {TEST_PATH}"
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print("\nTraining dataset shape:", train_df.shape)
    print("Testing dataset shape:", test_df.shape)

    if TARGET_COLUMN not in train_df.columns:
        raise ValueError("Target column missing from training data.")

    if TARGET_COLUMN not in test_df.columns:
        raise ValueError("Target column missing from testing data.")

    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    X_train = train_df.drop(columns=[TARGET_COLUMN])
    X_test = test_df.drop(columns=[TARGET_COLUMN])

    # Verify matching feature columns
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing feature columns do not match."
        )

    # --------------------------------------------------
    # EXPERIMENT A: FULL FEATURE SET
    # --------------------------------------------------

    all_results = []

    full_results = train_experiment(
        experiment_name="Experiment_A_Full",
        features=FULL_FEATURES,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    all_results.extend(full_results)

    # --------------------------------------------------
    # EXPERIMENT B: REDUCED FEATURE SET
    # --------------------------------------------------

    reduced_results = train_experiment(
        experiment_name="Experiment_B_Reduced",
        features=REDUCED_FEATURES,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    all_results.extend(reduced_results)
    # --------------------------------------------------
    # EXPERIMENT C: TECHNICAL ATTRIBUTES ONLY
    # --------------------------------------------------
    technical_results = train_experiment(
      experiment_name="Experiment_C_Technical",
      features=TECHNICAL_FEATURES,
      X_train=X_train,
      X_test=X_test,
      y_train=y_train,
      y_test=y_test
    )

    all_results.extend(technical_results)
    
    # --------------------------------------------------
    # SAVE MODEL COMPARISON RESULTS
    # --------------------------------------------------

    results_df = pd.DataFrame(all_results)

    results_path = RESULT_DIR / "model_comparison.csv"

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df[
            ["Experiment", "Model", "Features", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    print("\nResults saved to:", results_path)

    # --------------------------------------------------
    # BEST MODEL PER EXPERIMENT
    # --------------------------------------------------

    print("\nBEST MODEL PER EXPERIMENT (lowest MAE):")

    for experiment in results_df["Experiment"].unique():

        experiment_df = results_df[
            results_df["Experiment"] == experiment
        ]

        best_model = experiment_df.loc[
            experiment_df["MAE"].idxmin()
        ]

        print(
            f"{experiment}: {best_model['Model']} "
            f"(MAE: {best_model['MAE']:.4f})"
        )

    print("\nModel training and comparison completed successfully!")


# --------------------------------------------------
# SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
