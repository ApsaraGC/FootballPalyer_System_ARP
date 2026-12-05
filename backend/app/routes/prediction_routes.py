
from flask import Blueprint, current_app, jsonify, request

from backend.ml.predict import FEATURES


prediction_bp = Blueprint(
    "prediction",
    __name__,
    url_prefix="/api"
)


@prediction_bp.route("/health", methods=["GET"])
def health_check():
    """Check whether the API is running."""

    return jsonify({
        "status": "success",
        "message": "Football Player Rating API is running."
    }), 200


@prediction_bp.route("/predict", methods=["POST"])
def predict_player():
    """Predict a player's FIFA overall rating."""

    player_data = request.get_json(silent=True)

    if not isinstance(player_data, dict):
        return jsonify({
            "status": "error",
            "message": "Request body must contain valid JSON."
        }), 400

    missing_features = [
        feature for feature in FEATURES
        if feature not in player_data
    ]

    if missing_features:
        return jsonify({
            "status": "error",
            "message": "Missing required player attributes.",
            "missing_features": missing_features
        }), 400

    try:
        service = current_app.extensions["prediction_service"]

        predicted_rating = service.predict(player_data)

        return jsonify({
            "status": "success",
            "predicted_overall": predicted_rating,
            "message": "Player rating predicted successfully."
        }), 200

    except (TypeError, ValueError) as error:
        return jsonify({
            "status": "error",
            "message": str(error)
        }), 400

    except Exception:
        current_app.logger.exception("Prediction failed.")

        return jsonify({
            "status": "error",
            "message": "An internal prediction error occurred."
        }), 500
