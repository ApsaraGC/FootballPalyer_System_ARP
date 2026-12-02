
from pathlib import Path

import warnings
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "cleaned_players.csv"
)

TRAIN_DATA_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "training_data.csv"
)

MODEL_DIR = (
    PROJECT_ROOT / "saved_models" / "tuned_models_cv"
)

RESULT_DIR = (
    PROJECT_ROOT / "results" / "hyperparameter_tuning_cv"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TARGET_COLUMN = "overall"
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

RANDOM_STATE = 42
N_ITER = 5
N_SPLITS = 3


# --------------------------------------------------
# LOAD RAW TRAINING DATA
# --------------------------------------------------

def load_data():

    print("Loading raw cleaned dataset...")

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(RAW_DATA_PATH)

    if not TRAIN_DATA_PATH.exists():
        raise FileNotFoundError(TRAIN_DATA_PATH)

    raw_df = pd.read_csv(RAW_DATA_PATH)
    train_split = pd.read_csv(TRAIN_DATA_PATH)

    required_columns = FEATURES + [
        TARGET_COLUMN,
        GROUP_COLUMN
    ]

    missing = [
        col for col in required_columns
        if col not in raw_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in cleaned dataset: {missing}"
        )

    if GROUP_COLUMN not in train_split.columns:
        raise ValueError(
            "player_id is missing from training_data.csv"
        )

    # Use the training split only to identify training players.
    raw_df[GROUP_COLUMN] = pd.to_numeric(
        raw_df[GROUP_COLUMN],
        errors="coerce"
    )

    train_split[GROUP_COLUMN] = pd.to_numeric(
        train_split[GROUP_COLUMN],
        errors="coerce"
    )

    training_player_ids = set(
        train_split[GROUP_COLUMN].dropna().unique()
    )

    # Keep only records belonging to training players.
    df = raw_df[
        raw_df[GROUP_COLUMN].isin(training_player_ids)
    ].copy()

    # Clean target and group values.
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TARGET_COLUMN, GROUP_COLUMN]
    )

    df = df[
        df[TARGET_COLUMN].between(0, 100)
    ].copy()

    # Convert input features to numeric.
    for column in FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Replace infinite values with missing values.
    df[FEATURES] = df[FEATURES].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Check that every selected feature has usable values.
    empty_features = [
        column for column in FEATURES
        if df[column].notna().sum() == 0
    ]

    if empty_features:
        raise ValueError(
            f"Features contain no usable values: {empty_features}"
        )

    X = df[FEATURES]
    y = df[TARGET_COLUMN]
    groups = df[GROUP_COLUMN]

    print("\nTraining data information")
    print("-" * 50)
    print("Training records:", len(df))
    print("Unique training players:", groups.nunique())
    print("Number of features:", len(FEATURES))
    print("Target:", TARGET_COLUMN)

    return X, y, groups


# --------------------------------------------------
# DEFINE PIPELINES AND SEARCH SPACES
# --------------------------------------------------

def create_search_spaces():

    return {

        "Random Forest": {

            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                ))
            ]),

            "parameters": {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [15, 20, 25, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4]
            }
        },

        "XGBoost": {

            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", XGBRegressor(
                    objective="reg:squarederror",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=0
                ))
            ]),

            "parameters": {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [3, 4, 6, 8],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__subsample": [0.7, 0.8, 1.0],
                "model__colsample_bytree": [0.7, 0.8, 1.0]
            }
        },

        "Neural Network": {

            "pipeline": Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", MLPRegressor(
                    activation="relu",
                    solver="adam",
                    max_iter=300,
                    early_stopping=False,
                    random_state=RANDOM_STATE
                ))
            ]),

            "parameters": {
                "model__hidden_layer_sizes": [
                    (64, 32),
                    (128, 64),
                    (128, 64, 32)
                ],
                "model__learning_rate_init": [
                    0.0001,
                    0.001,
                    0.01
                ],
                "model__alpha": [
                    0.0001,
                    0.001,
                    0.01
                ]
            }
        }
    }


# --------------------------------------------------
# HYPERPARAMETER TUNING
# --------------------------------------------------

def tune_models(X, y, groups):

    cv = GroupKFold(n_splits=N_SPLITS)

    all_results = []

    search_spaces = create_search_spaces()

    for model_name, configuration in search_spaces.items():

        print("\n" + "=" * 60)
        print("TUNING:", model_name)
        print("=" * 60)

        search = RandomizedSearchCV(
            estimator=configuration["pipeline"],
            param_distributions=configuration["parameters"],
            n_iter=N_ITER,
            scoring="neg_mean_absolute_error",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=1,
            refit=True,
            return_train_score=True
        )

        search.fit(
            X,
            y,
            groups=groups
        )

        best_model = search.best_estimator_

        best_cv_mae = -search.best_score_

        print("\nBest parameters:")
        print(search.best_params_)

        print(
            "Best cross-validation MAE:",
            round(best_cv_mae, 4)
        )

        model_filename = (
            model_name.lower().replace(" ", "_")
            + "_tuned_cv.joblib"
        )

        model_path = MODEL_DIR / model_filename

        joblib.dump(best_model, model_path)

        all_results.append({
            "Model": model_name,
            "Best_CV_MAE": best_cv_mae,
            "Best_Parameters": str(search.best_params_),
            "Model_Path": str(
                model_path.relative_to(PROJECT_ROOT)
            )
        })

    return all_results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    X, y, groups = load_data()

    results = tune_models(
        X,
        y,
        groups
    )

    results_df = pd.DataFrame(results)

    output_path = (
        RESULT_DIR / "hyperparameter_tuning_cv_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING SUMMARY")
    print("=" * 60)

    print(
        results_df[
            ["Model", "Best_CV_MAE"]
        ].to_string(index=False)
    )

    print("\nResults saved to:", output_path)
    print("Models saved to:", MODEL_DIR)
    print("\nHyperparameter tuning completed!")


if __name__ == "__main__":
    main()
