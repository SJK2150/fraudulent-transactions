import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import lightgbm as lgb
import joblib
from imblearn.over_sampling import SMOTE

# ====================== STEP 1: LOAD THE PREPROCESSED DATA ====================== #
data = pd.read_csv("processed_fraud_data_for_10000.csv")

# ====================== STEP 2: DEFINE FEATURES AND TARGET ====================== #
# Drop columns that are not useful for modeling (identifiers, raw timestamps, etc.)
X = data.drop(columns=["isFraud", "timestamp", "nameOrig", "nameDest", "ip_address"], errors="ignore")
y = data["isFraud"]

# ====================== STEP 3: TRAIN-TEST SPLIT (STRATIFIED) ====================== #
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# ====================== STEP 4: RESAMPLE THE TRAINING DATA WITH SMOTE ====================== #
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("Resampled training set shape:", X_train_res.shape)

# ====================== STEP 5: HYPERPARAMETER TUNING WITH RANDOMIZEDSEARCHCV ====================== #
# Define a reduced parameter grid to speed up the search
param_dist = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, -1],  # -1 means no limit
    'num_leaves': [31, 50],
    'learning_rate': [0.01, 0.05, 0.1],
    'min_child_samples': [10, 20],
    'min_split_gain': [0, 0.001],
    'scale_pos_weight': [1, 2]  # After SMOTE, imbalance is reduced, so lower values might suffice
}

lgb_model = lgb.LGBMClassifier(random_state=42)

# Use RandomizedSearchCV with 3-fold CV and only 10 iterations to speed up training
random_search = RandomizedSearchCV(
    estimator=lgb_model, 
    param_distributions=param_dist, 
    scoring='f1', 
    cv=3, 
    n_iter=10, 
    n_jobs=-1, 
    verbose=1,
    random_state=42
)
random_search.fit(X_train_res, y_train_res)
print("Best parameters:", random_search.best_params_)

best_model = random_search.best_estimator_

# ====================== STEP 6: EVALUATE THE MODEL ON THE TEST SET ====================== #
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
roc_auc = roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])
print("ROC-AUC Score:", roc_auc)

# ====================== STEP 7: ADJUST THE DECISION THRESHOLD (OPTIONAL) ====================== #
# Lower the threshold to boost recall for fraud detection
y_prob = best_model.predict_proba(X_test)[:, 1]
threshold = 0.4  # Adjust based on validation performance
y_pred_adjusted = (y_prob >= threshold).astype(int)
print("\nClassification Report (Adjusted Threshold = {}):".format(threshold))
print(classification_report(y_test, y_pred_adjusted))
print("Confusion Matrix (Adjusted Threshold = {}):".format(threshold))
print(confusion_matrix(y_test, y_pred_adjusted))

# ====================== STEP 8: SAVE THE OPTIMIZED MODEL ====================== #
model_filename = "fraud_detection_model_lgbm_optimized.joblib"
joblib.dump(best_model, model_filename)
print(f"Model saved as '{model_filename}'")
