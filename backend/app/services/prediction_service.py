
import joblib
import numpy as np

from backend.ml.predict import FEATURES, prepare_player_data
from backend.app.config import MODEL_PATH


class PredictionService:
    """Handles player rating predictions."""

    def __init__(self):
        self.model = self._load_model()

    def _load_model(self):
        """Load the trained Random Forest pipeline once."""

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
                "Model features do not match the expected features."
            )

        return model

    def predict(self, player_data):
        """Predict one player's FIFA overall rating."""

        input_data = prepare_player_data(player_data)

        prediction = self.model.predict(input_data)

        rating = float(prediction[0])

        if not np.isfinite(rating):
            raise ValueError("The model returned an invalid prediction.")

        return round(rating, 2)
