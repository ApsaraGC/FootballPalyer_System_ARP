
from pathlib import Path

import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = (
    PROJECT_ROOT / "results" / "preprocessed" / "testing_data.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "tuned_models"
    / "random_forest_tuned.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "explainability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

TARGET_COLUMN = "overall"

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
    "weight_kg"
]

SAMPLE_SIZE = 1000


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Starting SHAP explainability analysis...")

    # Load testing data
    print("\nLoading testing dataset...")

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {TEST_PATH}"
        )

    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df[FEATURES]

    print("Testing dataset shape:", X_test.shape)

    # Load trained Random Forest model
    print("\nLoading trained Random Forest model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    print("Random Forest model loaded successfully.")

    # Select a reproducible sample for SHAP
    sample_size = min(SAMPLE_SIZE, len(X_test))

    X_sample = X_test.sample(
        n=sample_size,
        random_state=42
    )

    print("\nSHAP sample size:", len(X_sample))

    # --------------------------------------------------
    # SHAP EXPLANATION
    # --------------------------------------------------

    print("\nCreating SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(model)

    print("Calculating SHAP values...")

    shap_values = explainer(X_sample)

    print("SHAP values calculated successfully.")

    # --------------------------------------------------
    # GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------

    print("\nCalculating global feature importance...")

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Mean_Absolute_SHAP": np.abs(
            shap_values.values
        ).mean(axis=0)
    })

    importance_df = importance_df.sort_values(
        by="Mean_Absolute_SHAP",
        ascending=False
    )

    importance_path = (
        OUTPUT_DIR / "shap_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_path,
        index=False
    )

    print("\nSHAP feature importance:")
    print(importance_df.to_string(index=False))

    # --------------------------------------------------
    # SHAP BAR PLOT
    # --------------------------------------------------

    print("\nGenerating SHAP feature importance plot...")

    plt.figure(figsize=(10, 7))

    shap.summary_plot(
        shap_values.values,
        X_sample,
        feature_names=FEATURES,
        plot_type="bar",
        show=False
    )

    plt.title(
        "SHAP Global Feature Importance - Random Forest"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_feature_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # SHAP SUMMARY PLOT
    # --------------------------------------------------

    print("\nGenerating SHAP summary plot...")

    shap.summary_plot(
        shap_values.values,
        X_sample,
        feature_names=FEATURES,
        show=False
    )

    plt.title(
        "SHAP Summary Plot - Random Forest"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_summary_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------
    # SAVE SHAP VALUES
    # --------------------------------------------------

    shap_df = pd.DataFrame(
        shap_values.values,
        columns=FEATURES
    )

    shap_df.to_csv(
        OUTPUT_DIR / "shap_values.csv",
        index=False
    )

    # --------------------------------------------------
    # COMPLETION
    # --------------------------------------------------

    print("\nExplainability analysis completed successfully!")

    print("\nGenerated files:")
    print("- shap_feature_importance.csv")
    print("- shap_feature_importance.png")
    print("- shap_summary_plot.png")
    print("- shap_values.csv")

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
