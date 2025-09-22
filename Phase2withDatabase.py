import datetime
import pandas as pd
from pymongo import MongoClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# ----------------------- CONFIGURE CONNECTIONS ----------------------- #

# MongoDB Connection
mongo_client = MongoClient("mongodb://localhost:27017/")
mongo_db = mongo_client["fraud_detection_db"]
mongo_collection = mongo_db["transactions"]

# PostgreSQL Connection (SQL Database)
# Update these credentials with your actual details.
engine = create_engine("postgresql://postgres:jpssb104@localhost:5432/FraudProj")
Session = sessionmaker(bind=engine)
session = Session()

# ----------------------- FETCH DATA FROM MONGODB ----------------------- #

try:
    mongo_data = list(mongo_collection.find({}, {"_id": 0}))  # Exclude MongoDB's _id field
    mongo_df = pd.DataFrame(mongo_data)
    print(f"Fetched {len(mongo_df)} records from MongoDB.")
except Exception as e:
    print(f"Error fetching data from MongoDB: {e}")
    mongo_df = pd.DataFrame()

# ----------------------- FETCH DATA FROM SQL DATABASE ----------------------- #

try:
    # Retrieve all columns (except the auto-generated id) matching your CSV schema.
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

# ----------------------- MERGE DATA FROM BOTH SOURCES ----------------------- #

if not mongo_df.empty and not sql_df.empty:
    combined_df = pd.concat([mongo_df, sql_df], ignore_index=True)
elif not mongo_df.empty:
    combined_df = mongo_df
elif not sql_df.empty:
    combined_df = sql_df
else:
    combined_df = pd.DataFrame()
    print("No data available from either database.")
    exit()

# Ensure the timestamp column is in datetime format
if "timestamp" in combined_df.columns:
    combined_df["timestamp"] = pd.to_datetime(combined_df["timestamp"], errors='coerce')

# Optional: Clean column names if needed (e.g., remove extra whitespace)
combined_df.columns = combined_df.columns.str.strip()

# Verify the combined data by printing the first few rows
print("Combined data sample:")
print(combined_df.head())

# Close the SQL session
session.close()
