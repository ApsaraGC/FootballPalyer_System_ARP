
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cleaned_players.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "preprocessed"
MODEL_DIR = PROJECT_ROOT / "saved_models"

TRAIN_OUTPUT = OUTPUT_DIR / "training_data.csv"
TEST_OUTPUT = OUTPUT_DIR / "testing_data.csv"

PIPELINE_OUTPUT = MODEL_DIR / "preprocessing_pipeline.joblib"


# --------------------------------------------------
# TARGET AND FEATURES
# --------------------------------------------------

TARGET_COLUMN = "overall"

FEATURE_COLUMNS = [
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

METADATA_COLUMNS = [
    "player_id",
    "player_positions"
]


# --------------------------------------------------
# MAIN PREPROCESSING FUNCTION
# --------------------------------------------------

def main():

    print("Starting data preprocessing...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH, low_memory=False)

    print("\nDataset loaded successfully.")
    print("Original dataset shape:", df.shape)

    # --------------------------------------------------
    # 2. VALIDATE REQUIRED COLUMNS
    # --------------------------------------------------

    required_columns = (
        METADATA_COLUMNS
        + [TARGET_COLUMN]
        + FEATURE_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------
    # 3. PREPARE DATA
    # --------------------------------------------------

    selected_columns = (
        METADATA_COLUMNS
        + [TARGET_COLUMN]
        + FEATURE_COLUMNS
    )

    data = df[selected_columns].copy()

    data["player_id"] = pd.to_numeric(
        data["player_id"],
        errors="coerce"
    )

    data[TARGET_COLUMN] = pd.to_numeric(
        data[TARGET_COLUMN],
        errors="coerce"
    )

    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    data = data.dropna(
        subset=["player_id", TARGET_COLUMN]
    )

    data = data[
        data[TARGET_COLUMN].between(0, 100)
    ].copy()

    # --------------------------------------------------
    # 4. SELECT AVAILABLE FEATURES
    # --------------------------------------------------

    available_features = [
        column
        for column in FEATURE_COLUMNS
        if data[column].notna().any()
    ]

    if not available_features:
        raise ValueError(
            "No usable input features were found."
        )

    X = data[available_features].copy()
    y = data[TARGET_COLUMN].copy()

    groups = data["player_id"].copy()

    metadata = data[METADATA_COLUMNS].copy()

    print("\n--- SELECTED INPUT FEATURES ---")

    for feature in available_features:
        print(feature)

    print("\nNumber of usable records:", len(data))
    print("Number of unique players:", groups.nunique())
    print("Number of input features:", len(available_features))

    # --------------------------------------------------
    # 5. GROUP-BASED TRAIN-TEST SPLIT
    # --------------------------------------------------

    print("\nPerforming group-based train-test split...")

    group_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        group_split.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_test = y.iloc[test_indices].copy()

    # --------------------------------------------------
    # 6. VALIDATE PLAYER GROUP SEPARATION
    # --------------------------------------------------

    train_players = set(
        groups.iloc[train_indices]
    )

    test_players = set(
        groups.iloc[test_indices]
    )

    overlap = train_players.intersection(test_players)

    print("\n--- GROUP SPLIT VALIDATION ---")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("Training unique players:", len(train_players))
    print("Testing unique players:", len(test_players))

    print("Players appearing in both sets:", len(overlap))

    if overlap:
        raise ValueError(
            "Data leakage detected: player IDs appear in both sets."
        )

    print("\nGroup separation verified successfully.")

    # --------------------------------------------------
    # 7. BUILD PREPROCESSING PIPELINE
    # --------------------------------------------------

    preprocessing_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    X_train_processed = preprocessing_pipeline.fit_transform(
        X_train
    )

    X_test_processed = preprocessing_pipeline.transform(
        X_test
    )

    X_train_processed = pd.DataFrame(
        X_train_processed,
        columns=available_features
    )

    X_test_processed = pd.DataFrame(
        X_test_processed,
        columns=available_features
    )

    # --------------------------------------------------
    # 8. PRESERVE PLAYER METADATA
    # --------------------------------------------------

    train_metadata = (
        metadata.iloc[train_indices]
        .reset_index(drop=True)
    )

    test_metadata = (
        metadata.iloc[test_indices]
        .reset_index(drop=True)
    )

    # --------------------------------------------------
    # 9. SAVE TRAINING AND TESTING DATA
    # --------------------------------------------------

    train_data = pd.concat(
        [
            train_metadata,
            X_train_processed,
            y_train.reset_index(drop=True).rename(TARGET_COLUMN)
        ],
        axis=1
    )

    test_data = pd.concat(
        [
            test_metadata,
            X_test_processed,
            y_test.reset_index(drop=True).rename(TARGET_COLUMN)
        ],
        axis=1
    )

    train_data.to_csv(
        TRAIN_OUTPUT,
        index=False
    )

    test_data.to_csv(
        TEST_OUTPUT,
        index=False
    )

    # --------------------------------------------------
    # 10. SAVE PREPROCESSING PIPELINE
    # --------------------------------------------------

    joblib.dump(
        preprocessing_pipeline,
        PIPELINE_OUTPUT
    )

    # --------------------------------------------------
    # 11. FINAL SUMMARY
    # --------------------------------------------------

    print("\n--- PREPROCESSING SUMMARY ---")

    print("Training data shape:", train_data.shape)
    print("Testing data shape:", test_data.shape)

    print("\nMetadata columns preserved:")
    print(METADATA_COLUMNS)

    print("\nModel input features:")
    print(available_features)

    print("\nSaved files:")
    print("Training data:", TRAIN_OUTPUT)
    print("Testing data:", TEST_OUTPUT)
    print("Preprocessing pipeline:", PIPELINE_OUTPUT)

    print("\nData preprocessing completed successfully!")


# --------------------------------------------------
# SCRIPT ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
