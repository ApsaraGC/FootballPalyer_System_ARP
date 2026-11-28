
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cleaned_players.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "preprocessed"
MODEL_DIR = PROJECT_ROOT / "saved_models"


# Research target
TARGET_COLUMN = "overall"

# Initial candidate features.
# These are provisional and must be reviewed for target leakage.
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


def load_dataset():
    """Load the cleaned FIFA dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(
        DATASET_PATH,
        low_memory=False
    )

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


def prepare_features(df):
    """Select input features and target variable."""

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    available_features = [
        column
        for column in FEATURE_COLUMNS
        if column in df.columns
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    if not available_features:
        raise ValueError(
            "No suitable numerical input features found."
        )

    print("\n--- SELECTED INPUT FEATURES ---")
    print(available_features)

    X = df[available_features].copy()
    y = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    # Convert invalid numeric values to missing values
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Replace infinite values with missing values
    X = X.replace(
        [float("inf"), float("-inf")],
        pd.NA
    )

    # Remove rows with missing target values
    valid_target = y.notna() & y.between(0, 100)

    X = X.loc[valid_target]
    y = y.loc[valid_target]

    # Remove features that contain only missing values
    available_features = [
        column
        for column in X.columns
        if X[column].notna().any()
    ]

    X = X[available_features]

    if X.empty or X.shape[1] == 0:
        raise ValueError(
            "No usable input features remain after validation."
        )

    print("\nNumber of usable players:", len(X))
    print("Number of input features:", X.shape[1])

    return X, y, available_features


def split_dataset(X, y):
    """Split the dataset into training and testing sets."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\n--- DATASET SPLIT ---")
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    return X_train, X_test, y_train, y_test


def create_preprocessing_pipeline():
    """Create missing-value and scaling pipeline."""

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    return pipeline


def preprocess_data(
    X_train,
    X_test,
    y_train,
    y_test,
    features
):
    """Fit preprocessing on training data only."""

    pipeline = create_preprocessing_pipeline()

    X_train_scaled = pipeline.fit_transform(X_train)

    X_test_scaled = pipeline.transform(X_test)

    # Preserve feature names for later analysis
    X_train_processed = pd.DataFrame(
        X_train_scaled,
        columns=features,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        X_test_scaled,
        columns=features,
        index=X_test.index
    )

    # Save the fitted preprocessing pipeline
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pipeline,
        MODEL_DIR / "preprocessing_pipeline.joblib"
    )

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )


def save_processed_data(
    X_train,
    X_test,
    y_train,
    y_test
):
    """Save prepared training and testing datasets."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X_train.assign(
        overall=y_train
    ).to_csv(
        OUTPUT_DIR / "training_data.csv",
        index=False
    )

    X_test.assign(
        overall=y_test
    ).to_csv(
        OUTPUT_DIR / "testing_data.csv",
        index=False
    )

    print("\nProcessed datasets saved successfully.")


def main():

    print("Starting data preprocessing...")

    df = load_dataset()

    X, y, features = prepare_features(df)

    X_train, X_test, y_train, y_test = split_dataset(
        X,
        y
    )

    (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    ) = preprocess_data(
        X_train,
        X_test,
        y_train,
        y_test,
        features
    )

    save_processed_data(
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )

    print("\nData preprocessing completed successfully!")
    print("Training features:", X_train_processed.shape)
    print("Testing features:", X_test_processed.shape)


if __name__ == "__main__":
    main()
