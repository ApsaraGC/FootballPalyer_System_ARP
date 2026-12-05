
from pathlib import Path

from flask import Flask, send_from_directory

from backend.app.routes.prediction_routes import prediction_bp
from backend.app.services.prediction_service import PredictionService


# Locate the frontend directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def create_app():
    """Create and configure the Flask application."""

    app = Flask(
        __name__,
        static_folder=str(FRONTEND_DIR),
        static_url_path=""
    )

    prediction_service = PredictionService()

    app.extensions["prediction_service"] = prediction_service

    # Register API routes.
    app.register_blueprint(prediction_bp)

    # Serve the frontend homepage.
    @app.route("/")
    def home():
        return send_from_directory(FRONTEND_DIR, "index.html")

    return app
