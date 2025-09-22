import datetime
import pandas as pd
from pymongo import MongoClient
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

# ----------------------- CONFIGURE CONNECTIONS ----------------------- #

# MongoDB Configuration
mongo_client = MongoClient("mongodb://localhost:27017/")
mongo_db = mongo_client["fraud_detection_db"]
mongo_collection = mongo_db["transactions"]

# SQL Database Configuration (PostgreSQL Example)
# Replace these credentials with your own details.
engine = create_engine("postgresql://postgres:jpssb104@localhost:5432/FraudProj")
Base = declarative_base()

# Define a SQLAlchemy model that matches your CSV columns exactly.
class Transaction(Base):
    __tablename__ = 'transactions'
    id = Column(Integer, primary_key=True)
    step = Column(Float)  # or Integer, depending on your data type
    type = Column(String)
    amount = Column(Float)
    nameOrig = Column(String)
    oldbalanceOrg = Column(Float)
    newbalanceOrig = Column(Float)
    nameDest = Column(String)
    oldbalanceDest = Column(Float)
    newbalanceDest = Column(Float)
    isFraud = Column(Boolean, default=False)         # Using original column name "isFraud"
    isFlaggedFraud = Column(Boolean, default=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    ip_address = Column(String)
    txn_count_24h = Column(Float)
    avg_amount_7d = Column(Float)
    txn_frequency = Column(Float)
    days_since_last_txn = Column(Float)

# ----------------------- DROP AND CREATE TABLE ----------------------- #
# Drop the existing table (if it exists) and recreate it.
Base.metadata.drop_all(engine, tables=[Transaction.__table__])
Base.metadata.create_all(engine)

Session = sessionmaker(bind=engine)
session = Session()

# ----------------------- READ CSV DATA ----------------------- #

# Replace with your CSV file name
csv_file = "enhanced_fraud_dataset_for_10000.csv"
data = pd.read_csv(csv_file)

# Clean column names: remove any extra spaces
data.columns = data.columns.str.strip()

# Convert timestamp to datetime if present; otherwise, create a default timestamp.
if "timestamp" in data.columns:
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors='coerce')
else:
    data["timestamp"] = datetime.datetime.utcnow()

# Ensure that the 'isFraud' column is present and fill any NaN with 0.
if "isFraud" not in data.columns:
    data["isFraud"] = False
else:
    data["isFraud"] = data["isFraud"].fillna(0).astype(int)

# ----------------------- LOAD DATA INTO MONGODB ----------------------- #

records = data.to_dict("records")
try:
    mongo_result = mongo_collection.insert_many(records)
    print(f"Inserted {len(mongo_result.inserted_ids)} records into MongoDB.")
except Exception as e:
    print(f"Error inserting into MongoDB: {e}")

# ----------------------- LOAD DATA INTO SQL DATABASE ----------------------- #

transactions_to_insert = []
for index, row in data.iterrows():
    t = Transaction(
        step = float(row.get("step", 0)),
        type = row.get("type"),
        amount = float(row.get("amount", 0.0)),
        nameOrig = row.get("nameOrig"),
        oldbalanceOrg = float(row.get("oldbalanceOrg", 0.0)),
        newbalanceOrig = float(row.get("newbalanceOrig", 0.0)),
        nameDest = row.get("nameDest"),
        oldbalanceDest = float(row.get("oldbalanceDest", 0.0)),
        newbalanceDest = float(row.get("newbalanceDest", 0.0)),
        isFraud = bool(row.get("isFraud")),
        isFlaggedFraud = bool(row.get("isFlaggedFraud")) if row.get("isFlaggedFraud") is not None else False,
        timestamp = row.get("timestamp") if pd.notnull(row.get("timestamp")) else datetime.datetime.utcnow(),
        ip_address = row.get("ip_address"),
        txn_count_24h = float(row.get("txn_count_24h", 0.0)),
        avg_amount_7d = float(row.get("avg_amount_7d", 0.0)),
        txn_frequency = float(row.get("txn_frequency", 0.0)),
        days_since_last_txn = float(row.get("days_since_last_txn", 0.0))
    )
    transactions_to_insert.append(t)

try:
    session.bulk_save_objects(transactions_to_insert)
    session.commit()
    print(f"Inserted {len(transactions_to_insert)} records into the SQL database.")
except Exception as e:
    session.rollback()
    print(f"Error inserting into SQL database: {e}")

session.close()
