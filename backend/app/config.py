
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "tuned_models_cv"
    / "random_forest_tuned_cv.joblib"
)

DEBUG = True
