# Model Evaluation and Experimental Results

## 1. Model Development

Three regression algorithms were investigated for estimating FIFA player overall ratings:

- Random Forest Regression
- XGBoost Regression
- Neural Network Regression using MLPRegressor

Three feature configurations were compared: Full Features (12), Reduced Features (9), and Technical Only (6).

## 2. Cross-Validation

GroupKFold cross-validation was performed using three folds. Player IDs were grouped to prevent records belonging to the same player from appearing in both training and validation sets.

The Full Features configuration achieved the strongest average performance:

- MAE: 0.5015
- RMSE: 0.8224
- R²: 0.9864

The Reduced Features and Technical Only configurations achieved lower performance.

## 3. Hyperparameter Tuning

RandomizedSearchCV was used to tune the Random Forest, XGBoost and Neural Network models.

The tuned Random Forest achieved a test MAE of 0.4723, RMSE of 0.7940 and R² of 0.9872.

## 4. Interpretation

The results indicate that the selected FIFA player attributes provide strong predictive information about FIFA overall ratings. However, the contribution of potential, market value and wage requires careful consideration because these variables may be closely related to the overall rating.

The results should therefore be interpreted as estimates of FIFA overall ratings, rather than predictions of future real-world football performance.

## 5. Further Analysis

Further analysis includes SHAP explainability, position-based evaluation and detailed prediction error analysis using the tuned Random Forest model.