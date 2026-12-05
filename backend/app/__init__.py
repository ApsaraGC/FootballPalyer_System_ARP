
from flask import Flask

from backend.app.routes.prediction_routes import prediction_bp
from backend.app.services.prediction_service import PredictionService


def create_app():
    """Create and configure the Flask application."""

    app = Flask(__name__)

    # Load the trained model once during application startup.
    prediction_service = PredictionService()

    app.extensions["prediction_service"] = prediction_service

    # Register API routes.
    app.register_blueprint(prediction_bp)

    return app
