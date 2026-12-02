
from pathlib import Path

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold

from xgboost import XGBRegressor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "training_data.csv"
)

MODEL_DIR = PROJECT_ROOT / "saved_models" / "tuned_models"
RESULT_DIR = PROJECT_ROOT / "results" / "hyperparameter_tuning"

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


# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

def load_data():

    print("Loading training data...")

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(TRAIN_PATH)

    df = pd.read_csv(TRAIN_PATH)

    required_columns = FEATURES + [
        TARGET_COLUMN,
        GROUP_COLUMN
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[FEATURES]
    y = df[TARGET_COLUMN]
    groups = df[GROUP_COLUMN]

    if groups.isna().any():
        raise ValueError("Missing player IDs found.")

    print("Training records:", len(df))
    print("Unique players:", groups.nunique())
    print("Features:", len(FEATURES))

    return X, y, groups


# --------------------------------------------------
# DEFINE MODELS AND SEARCH SPACES
# --------------------------------------------------

def create_search_spaces():

    return {

        "Random Forest": {
            "model": RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=-1
            ),

            "parameters": {
                "n_estimators": [100, 200, 300],
                "max_depth": [15, 20, 25, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4]
            }
        },

        "XGBoost": {
            "model": XGBRegressor(
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0
            ),

            "parameters": {
                "n_estimators": [100, 200, 300],
                "max_depth": [3, 4, 6, 8],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.7, 0.8, 1.0],
                "colsample_bytree": [0.7, 0.8, 1.0]
            }
        },

        "Neural Network": {
            "model": MLPRegressor(
                activation="relu",
                solver="adam",
                max_iter=200,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=15,
                random_state=RANDOM_STATE
            ),

            "parameters": {
                "hidden_layer_sizes": [
                    (64, 32),
                    (128, 64),
                    (128, 64, 32)
                ],
                "learning_rate_init": [
                    0.0001,
                    0.001,
                    0.01
                ],
                "alpha": [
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

    cv = GroupKFold(n_splits=3)

    all_results = []

    search_spaces = create_search_spaces()

    for model_name, configuration in search_spaces.items():

        print("\n" + "=" * 60)
        print("TUNING:", model_name)
        print("=" * 60)

        search = RandomizedSearchCV(
            estimator=configuration["model"],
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

        print("\nBest parameters:")
        print(search.best_params_)

        print(
            "Best cross-validation MAE:",
            round(-search.best_score_, 4)
        )

        model_filename = (
            model_name.lower().replace(" ", "_")
            + "_tuned.joblib"
        )

        model_path = MODEL_DIR / model_filename

        joblib.dump(best_model, model_path)

        all_results.append({
            "Model": model_name,
            "Best_CV_MAE": -search.best_score_,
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
        RESULT_DIR / "hyperparameter_tuning_results.csv"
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
    print("\nHyperparameter tuning completed!")


if __name__ == "__main__":
    main()
