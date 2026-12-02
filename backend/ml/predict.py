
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
# Keep this order consistent with model training.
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
        raise TypeError("Loaded model does not support prediction.")

    expected_features = list(model.feature_names_in_)

    if expected_features != FEATURES:
        raise ValueError(
            "Model features do not match the prediction feature list."
        )

    return model


# --------------------------------------------------
# PREPARE PLAYER INPUT
# --------------------------------------------------

def prepare_player_data(player_data):
    """Validate and prepare one player's raw attributes."""

    if not isinstance(player_data, dict):
        raise TypeError("Player data must be supplied as a dictionary.")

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

        if value is None or value == "":
            values[feature] = np.nan
            continue

        try:
            values[feature] = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid numeric value for {feature}: {value}"
            )

        if not np.isfinite(values[feature]):
            raise ValueError(
                f"{feature} must be a finite number or missing."
            )

    return pd.DataFrame([values], columns=FEATURES)


# --------------------------------------------------
# PREDICT PLAYER OVERALL RATING
# --------------------------------------------------

def predict_player_rating(player_data):
    """Predict a player's FIFA overall rating."""

    model = load_model()

    input_data = prepare_player_data(player_data)

    prediction = model.predict(input_data)

    predicted_rating = float(prediction[0])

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
