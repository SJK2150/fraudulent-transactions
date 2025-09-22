import datetime
import pandas as pd
import numpy as np
from pymongo import MongoClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import lightgbm as lgb
import joblib
from imblearn.over_sampling import SMOTE

# ====================== STEP 1: LOAD DATA FROM DATABASES ====================== #

# --- MongoDB Connection ---
mongo_client = MongoClient("mongodb://localhost:27017/")
mongo_db = mongo_client["fraud_detection_db"]
mongo_collection = mongo_db["transactions"]

try:
    # Fetch all documents; exclude MongoDB's _id field.
    mongo_data = list(mongo_collection.find({}, {"_id": 0}))
    mongo_df = pd.DataFrame(mongo_data)
    print(f"Fetched {len(mongo_df)} records from MongoDB.")
except Exception as e:
    print(f"Error fetching data from MongoDB: {e}")
    mongo_df = pd.DataFrame()

# --- SQL Database Connection ---
# Replace with your actual credentials and database name.
engine = create_engine("postgresql://postgres:jpssb104@localhost:5432/FraudProj")
try:
    sql_query = text("""
        SELECT 
            step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, 
            nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud, 
            timestamp, ip_address, txn_count_24h, avg_amount_7d, txn_frequency, days_since_last_txn
        FROM transactions
    """)
    sql_df = pd.read_sql(sql_query, con=engine)
    print(f"Fetched {len(sql_df)} records from SQL database.")
except Exception as e:
    print(f"Error fetching data from SQL database: {e}")
    sql_df = pd.DataFrame()

# --------------------- MERGE DATA FROM BOTH SOURCES --------------------- #
if not mongo_df.empty and not sql_df.empty:
    data = pd.concat([mongo_df, sql_df], ignore_index=True)
elif not mongo_df.empty:
    data = mongo_df
elif not sql_df.empty:
    data = sql_df
else:
    print("No data available from either database.")
    exit()

# Clean column names: remove extra spaces.
data.columns = data.columns.str.strip()

# Ensure the timestamp column is in datetime format.
if "timestamp" in data.columns:
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors='coerce')

# --------------------- UNIFY THE FRAUD INDICATOR COLUMN --------------------- #
# Your original CSV uses "isFraud". If one source uses "is_fraud", rename it.
if "is_fraud" in data.columns and "isFraud" not in data.columns:
    data.rename(columns={"is_fraud": "isFraud"}, inplace=True)
# Fill any missing values in "isFraud" with 0.
data["isFraud"] = data["isFraud"].fillna(0).astype(int)

# --------------------- PREPROCESS CATEGORICAL FEATURES --------------------- #
# For modeling, we need to ensure all features are numeric.
# Encode the "type" column if it exists.
if "type" in data.columns:
    le = LabelEncoder()
    data["type"] = le.fit_transform(data["type"])
    
# (If you need to encode other categorical columns, do it here.)

# Print first few rows for verification.
print("Combined data sample:")
print(data.head())

# ====================== STEP 2: DEFINE FEATURES AND TARGET ====================== #
# Use "isFraud" as the target.
y = data["isFraud"]

# Drop columns that are not used for modeling.
# We drop: isFraud (target), timestamp, nameOrig, nameDest, and ip_address.
drop_cols = ["isFraud", "timestamp", "nameOrig", "nameDest", "ip_address"]
X = data.drop(columns=drop_cols, errors="ignore")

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
param_dist = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, -1],  # -1 means no limit
    'num_leaves': [31, 50],
    'learning_rate': [0.01, 0.05, 0.1],
    'min_child_samples': [10, 20],
    'min_split_gain': [0, 0.001],
    'scale_pos_weight': [1, 2]  # After SMOTE, imbalance is reduced.
}

lgb_model = lgb.LGBMClassifier(random_state=42)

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
y_prob = best_model.predict_proba(X_test)[:, 1]
threshold = 0.4  # Adjust this threshold based on validation performance
y_pred_adjusted = (y_prob >= threshold).astype(int)
print("\nClassification Report (Adjusted Threshold = {}):".format(threshold))
print(classification_report(y_test, y_pred_adjusted))
print("Confusion Matrix (Adjusted Threshold = {}):".format(threshold))
print(confusion_matrix(y_test, y_pred_adjusted))

# ====================== STEP 8: SAVE THE OPTIMIZED MODEL ====================== #
model_filename = "fraud_detection_model_lgbm_optimized_new.joblib"
joblib.dump(best_model, model_filename)
print(f"Model saved as '{model_filename}'")
