import threading
import datetime
import json
import time
import pandas as pd
from flask import Flask, request, jsonify
import joblib
from pymongo import MongoClient
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from flask_cors import CORS

###############################################
#  Load Pre-trained Fraud Detection Model
###############################################
model = joblib.load("fraud_detection_model_lgbm_optimized_new.joblib")

###############################################
#  Database Connections
###############################################

# MongoDB Connection (local)
mongo_client = MongoClient("mongodb://localhost:27017/", serverSelectionTimeoutMS=5000)
mongo_db = mongo_client["fraud_detection_db"]
mongo_collection = mongo_db["transactions"]

# PostgreSQL Connection (local)
engine = create_engine("postgresql://postgres:jpssb104@localhost:5432/FraudProj")
Base = declarative_base()

# Define SQLAlchemy Model
class Transaction(Base):
    __tablename__ = 'transactions'
    id = Column(Integer, primary_key=True)
    step = Column(Float)
    type = Column(String)
    amount = Column(Float)
    oldbalanceOrg = Column(Float)
    newbalanceOrig = Column(Float)
    oldbalanceDest = Column(Float)
    newbalanceDest = Column(Float)
    isFraud = Column(Boolean, default=False)
    isFlaggedFraud = Column(Boolean, default=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    txn_count_24h = Column(Float)
    avg_amount_7d = Column(Float)
    txn_frequency = Column(Float)
    days_since_last_txn = Column(Float)

# Session factory
SessionLocal = sessionmaker(bind=engine)

###############################################
#  Flask API for On-Demand Predictions
###############################################

app = Flask(__name__)
CORS(app)

@app.route("/predict", methods=["POST"])
def predict_api():
    try:
        data = request.get_json(force=True)
    except Exception as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    required_features = [
        "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest", "txn_count_24h", 
        "avg_amount_7d", "txn_frequency", "days_since_last_txn", "isFlaggedFraud"
    ]
    
    df = pd.DataFrame([data])
    for feature in required_features:
        if feature not in df.columns:
            df[feature] = 0

    df["type"] = df["type"].astype(str).astype("category").cat.codes
    df = df[required_features]

    try:
        prediction = model.predict(df)[0]
    except Exception as e:
        return jsonify({"error": f"Prediction error: {str(e)}"}), 500

    data["isFraud"] = bool(prediction)
    data["predicted_at"] = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    return jsonify({"prediction": bool(prediction)}), 200

# In-memory transactions list
transactions_list = []

@app.route("/transactions", methods=["GET", "POST"])
def transactions():
    if request.method == "POST":
        try:
            data = request.get_json(force=True)
            prediction_features = [
                "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
                "oldbalanceDest", "newbalanceDest", "txn_count_24h",
                "avg_amount_7d", "txn_frequency", "days_since_last_txn", "isFlaggedFraud"
            ]
            filtered_data = {k: v for k, v in data.items() if k in prediction_features}
            for feature in prediction_features:
                if feature not in filtered_data:
                    filtered_data[feature] = 0  

            df = pd.DataFrame([filtered_data])
            df["type"] = df["type"].astype(str).astype("category").cat.codes
            prediction = model.predict(df)[0]
            data["isFraud"] = bool(prediction)
            transactions_list.append(data)
            return jsonify({"message": "Transaction added successfully!", "isFraud": bool(prediction)}), 201

        except Exception as e:
            return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500

    elif request.method == "GET":
        print("GET /transactions called")
        try:
            mongo_transactions = list(
                mongo_collection.find({}, {"_id": 0}, maxTimeMS=5000).limit(50)
            )
        except Exception as e:
            print("MongoDB query error:", e)
            mongo_transactions = []
        all_transactions = transactions_list + mongo_transactions  
        return jsonify(all_transactions), 200

###############################################
#  Run Flask API
###############################################

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=True, port=5000)
