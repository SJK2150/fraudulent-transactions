from kafka import KafkaConsumer
import json
import joblib
import pandas as pd

model = joblib.load("fraud_detection_model_lgbm_optimized_new.joblib")

consumer = KafkaConsumer(
    'transactions',
    bootstrap_servers='localhost:9092',
    auto_offset_reset='earliest',
    value_deserializer=lambda m: json.loads(m.decode('utf-8'))
)

print("Consumer is listening...")

for message in consumer:
    data = message.value
    df = pd.DataFrame([data])
    df["type"] = df["type"].astype("category").cat.codes
    prediction = model.predict(df)[0]
    print(f"⚡ Transaction: {data['amount']} | Fraud: {bool(prediction)}")
