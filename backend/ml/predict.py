
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "tuned_models_cv"
    / "random_forest_tuned_cv.joblib"
)


# --------------------------------------------------
# MODEL FEATURES
# --------------------------------------------------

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
    "weight_kg",
]


# --------------------------------------------------
# INPUT VALIDATION LIMITS
# --------------------------------------------------

VALIDATION_RANGES = {
    "age": (16, 54),
    "potential": (40, 95),
    "value_eur": (0, None),
    "wage_eur": (0, None),
    "pace": (0, 100),
    "shooting": (0, 100),
    "passing": (0, 100),
    "dribbling": (0, 100),
    "defending": (0, 100),
    "physic": (0, 100),
    "height_cm": (130, 220),
    "weight_kg": (30, 150),
}


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

def load_model():
    """Load the final tuned Random Forest pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict"):
        raise TypeError(
            "Loaded model does not support prediction."
        )

    expected_features = list(model.feature_names_in_)

    if expected_features != FEATURES:
        raise ValueError(
            "Model features do not match the prediction feature list."
        )

    return model


# --------------------------------------------------
# PREPARE AND VALIDATE PLAYER INPUT
# --------------------------------------------------

def prepare_player_data(player_data):
    """Validate and prepare one player's raw attributes."""

    if not isinstance(player_data, dict):
        raise TypeError(
            "Player data must be supplied as a dictionary."
        )

    missing_features = [
        feature
        for feature in FEATURES
        if feature not in player_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    values = {}

    for feature in FEATURES:

        value = player_data[feature]

        # Allow missing values for median imputation.
        if value is None or (
            isinstance(value, str) and value.strip() == ""
        ):
            values[feature] = np.nan
            continue

        # Convert to numerical value.
        try:
            numeric_value = float(value)

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numeric value for {feature}: {value}"
            )

        # Reject infinity and non-finite numbers.
        if not np.isfinite(numeric_value):
            raise ValueError(
                f"{feature} must be a finite number or missing."
            )

        # Apply feature-specific validation.
        minimum, maximum = VALIDATION_RANGES[feature]

        if minimum is not None and numeric_value < minimum:
            raise ValueError(
                f"{feature} must be at least {minimum}."
            )

        if maximum is not None and numeric_value > maximum:
            raise ValueError(
                f"{feature} must not exceed {maximum}."
            )

        values[feature] = numeric_value

    return pd.DataFrame(
        [values],
        columns=FEATURES
    )


# --------------------------------------------------
# PREDICT PLAYER OVERALL RATING
# --------------------------------------------------

def predict_player_rating(player_data):
    """Predict a player's FIFA overall rating."""

    input_data = prepare_player_data(player_data)

    model = load_model()

    prediction = model.predict(input_data)

    predicted_rating = float(prediction[0])

    if not np.isfinite(predicted_rating):
        raise ValueError(
            "The model returned an invalid prediction."
        )

    return round(predicted_rating, 2)


# --------------------------------------------------
# TEST PREDICTION MODULE
# --------------------------------------------------

if __name__ == "__main__":

    dataset_path = (
        PROJECT_ROOT
        / "dataset"
        / "processed"
        / "cleaned_players.csv"
    )

    dataset = pd.read_csv(dataset_path)

    sample_player = dataset.iloc[0]

    player_input = {
        feature: sample_player[feature]
        for feature in FEATURES
    }

    predicted_rating = predict_player_rating(player_input)

    print("\nPrediction test successful")
    print("---------------------------")
    print("Player:", sample_player["short_name"])
    print("Actual overall:", sample_player["overall"])
    print("Predicted overall:", predicted_rating)
