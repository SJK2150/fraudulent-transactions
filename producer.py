from kafka import KafkaProducer
import json
import time
import random

producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

# Simulate transactions
while True:
    transaction = {
        "step": random.randint(1, 744),
        "type": "TRANSFER",
        "amount": round(random.uniform(10, 10000), 2),
        "oldbalanceOrg": random.randint(0, 5000),
        "newbalanceOrig": random.randint(0, 5000),
        "oldbalanceDest": random.randint(0, 5000),
        "newbalanceDest": random.randint(0, 5000),
        "txn_count_24h": random.randint(0, 100),
        "avg_amount_7d": random.randint(100, 1000),
        "txn_frequency": random.random(),
        "days_since_last_txn": random.randint(0, 30),
        "isFlaggedFraud": 0
    }

    print(f"Producing: {transaction}")
    producer.send('transactions', value=transaction)
    time.sleep(1)
