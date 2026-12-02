
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "dataset" / "processed" / "cleaned_players.csv"
)

TRAIN_IDS_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "training_data.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "cross_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TARGET = "overall"
GROUP = "player_id"

FEATURE_SETS = {
    "Full Features": [
        "age", "potential", "value_eur", "wage_eur",
        "pace", "shooting", "passing", "dribbling",
        "defending", "physic", "height_cm", "weight_kg"
    ],

    "Reduced Features": [
        "age", "pace", "shooting", "passing",
        "dribbling", "defending", "physic",
        "height_cm", "weight_kg"
    ],

    "Technical Only": [
        "pace", "shooting", "passing",
        "dribbling", "defending", "physic"
    ]
}


# --------------------------------------------------
# CROSS-VALIDATION
# --------------------------------------------------

def run_cross_validation(df, experiment_name, features):

    print("\n" + "=" * 60)
    print("Experiment:", experiment_name)
    print("=" * 60)

    X = df[features].copy()
    y = df[TARGET].copy()
    groups = df[GROUP].copy()

    # Convert feature columns to numeric.
    X = X.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values with missing values.
    X = X.replace([np.inf, -np.inf], np.nan)

    # Convert target to numeric.
    y = pd.to_numeric(y, errors="coerce")

    # Remove invalid target and player ID records.
    valid_mask = (
        y.notna()
        & groups.notna()
        & y.between(0, 100)
    )

    X = X.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)
    groups = groups.loc[valid_mask].reset_index(drop=True)

    # At least three unique players are required.
    if groups.nunique() < 3:
        raise ValueError(
            "At least three unique players are required for GroupKFold."
        )

    cv = GroupKFold(n_splits=3)

    fold_results = []

    for fold, (train_index, val_index) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        X_train = X.iloc[train_index]
        X_val = X.iloc[val_index]

        y_train = y.iloc[train_index]
        y_val = y.iloc[val_index]

        train_groups = set(groups.iloc[train_index])
        val_groups = set(groups.iloc[val_index])

        # Ensure no player appears in both sets.
        if train_groups.intersection(val_groups):
            raise ValueError(
                f"Player overlap detected in fold {fold}!"
            )

        # Remove features completely missing in training data.
        usable_features = [
            feature
            for feature in features
            if X_train[feature].notna().any()
        ]

        if not usable_features:
            raise ValueError(
                f"No usable features in fold {fold}."
            )

        X_train_fold = X_train[usable_features]
        X_val_fold = X_val[usable_features]

        # Imputation is fitted only on the training fold.
        model = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "random_forest",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=20,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

        # Train model.
        model.fit(X_train_fold, y_train)

        # Predict validation records.
        predictions = model.predict(X_val_fold)

        # Calculate evaluation metrics.
        mae = mean_absolute_error(y_val, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_val, predictions)
        )

        r2 = r2_score(y_val, predictions)

        print(f"\nFold {fold}")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")

        fold_results.append({
            "Experiment": experiment_name,
            "Fold": fold,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Features_Used": len(usable_features),
            "Training_Records": len(train_index),
            "Validation_Records": len(val_index),
            "Training_Players": len(train_groups),
            "Validation_Players": len(val_groups)
        })

    return fold_results


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Starting improved GroupKFold cross-validation...")

    # Check required files.
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not TRAIN_IDS_PATH.exists():
        raise FileNotFoundError(
            f"Training IDs file not found: {TRAIN_IDS_PATH}"
        )

    # Load cleaned dataset and training IDs.
    df = pd.read_csv(DATA_PATH)

    train_ids_df = pd.read_csv(TRAIN_IDS_PATH)

    if GROUP not in df.columns:
        raise ValueError(
            f"Missing player ID column in dataset: {GROUP}"
        )

    if GROUP not in train_ids_df.columns:
        raise ValueError(
            f"Missing player ID column in training file: {GROUP}"
        )

    # Convert player IDs to numeric.
    train_ids = pd.to_numeric(
        train_ids_df[GROUP],
        errors="coerce"
    ).dropna().unique()

    df[GROUP] = pd.to_numeric(
        df[GROUP],
        errors="coerce"
    )

    # Keep only players from the original training split.
    df = df[df[GROUP].isin(train_ids)].copy()

    print("Training-only dataset shape:", df.shape)
    print("Training unique players:", df[GROUP].nunique())

    required = [TARGET, GROUP]

    for column in required:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    # Run all feature experiments.
    all_results = []

    for experiment_name, features in FEATURE_SETS.items():

        missing = [
            feature
            for feature in features
            if feature not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing features: {missing}"
            )

        results = run_cross_validation(
            df,
            experiment_name,
            features
        )

        all_results.extend(results)

    # Create detailed results.
    results_df = pd.DataFrame(all_results)

    detailed_path = (
        OUTPUT_DIR / "cross_validation_results.csv"
    )

    results_df.to_csv(
        detailed_path,
        index=False
    )

    # Calculate mean and standard deviation.
    summary = (
        results_df.groupby("Experiment")
        .agg({
            "MAE": ["mean", "std"],
            "RMSE": ["mean", "std"],
            "R2": ["mean", "std"]
        })
    )

    summary_path = (
        OUTPUT_DIR / "cross_validation_summary.csv"
    )

    summary.to_csv(summary_path)

    # Display summary.
    print("\n" + "=" * 60)
    print("IMPROVED CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    print(summary.round(4))

    print("\nDetailed results:", detailed_path)
    print("Summary results:", summary_path)

    print(
        "\nImproved GroupKFold cross-validation completed!"
    )


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    main()
