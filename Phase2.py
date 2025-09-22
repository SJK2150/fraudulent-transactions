import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# ============================ STEP 1: LOAD & EXPLORE DATASET ============================ #

# Load the dataset (adjust file_path to your CSV file)
file_path = "enhanced_fraud_dataset_for_10000.csv"
df = pd.read_csv(file_path)

# Display basic information and the first few rows
print("Dataset Info:")
print(df.info())
print("\nFirst 5 rows:")
print(df.head())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# ============================ STEP 2: EXPLORATORY DATA ANALYSIS (EDA) ============================ #

# Fraud distribution plot
plt.figure(figsize=(6, 4))
sns.countplot(x='isFraud', data=df, palette='Set2')
plt.title("Fraud vs Non-Fraud Distribution")
plt.xlabel("isFraud (0 = Not Fraud, 1 = Fraud)")
plt.ylabel("Count")
plt.show()

# Transaction amount distribution plot
plt.figure(figsize=(8, 4))
sns.histplot(df['amount'], bins=30, kde=True)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.show()

# Fraud by transaction type (if 'type' column exists)
if 'type' in df.columns:
    plt.figure(figsize=(8, 4))
    sns.countplot(x='type', hue='isFraud', data=df, palette='Set2')
    plt.title("Fraud Cases by Transaction Type")
    plt.xlabel("Transaction Type")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.show()

# ============================ STEP 3: ADD DUMMY COLUMNS ============================ #

# Add dummy timestamps: generate random dates within the last 6 months (assuming current date is 2024-02-20)
df['timestamp'] = pd.to_datetime("2024-02-20") - pd.to_timedelta(np.random.randint(0, 180, size=len(df)), unit='D')

# Add dummy locations: random city-country pairs
locations = ["New York, USA", "London, UK", "Paris, France", "Berlin, Germany", "Sydney, Australia", "Mumbai, India"]
df['location'] = np.random.choice(locations, size=len(df))

# Add dummy IP addresses: generate random valid IP addresses
df['ip_address'] = [".".join(map(str, np.random.randint(1, 255, 4))) for _ in range(len(df))]

# Add dummy user transaction history features:
df['avg_transaction_amt'] = np.random.randint(100, 10000, size=len(df))
df['transaction_count'] = np.random.randint(5, 50, size=len(df))

# ============================ STEP 4: FEATURE ENGINEERING ============================ #

# Convert timestamp to datetime (already done above) and extract time-based features
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
df["is_night"] = ((df["hour"] < 6) | (df["hour"] > 22)).astype(int)

# Calculate a dummy transaction velocity feature per user (difference in seconds between transactions)
# For simplicity, we fill NaN (first transaction per user) with 0
df["transaction_velocity"] = df.groupby("nameOrig")["timestamp"].diff().dt.total_seconds().fillna(0)

# Calculate the deviation of the transaction amount from the user's average transaction amount
df["amount_deviation"] = abs(df["amount"] - df["avg_transaction_amt"])

# Create a ratio feature: amount to old balance ratio (if 'oldbalanceOrg' exists, else use avg_transaction_amt)
if 'oldbalanceOrg' in df.columns:
    df["amount_to_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)  # add 1 to avoid division by zero
else:
    df["amount_to_balance_ratio"] = df["amount"] / (df["avg_transaction_amt"] + 1)

# Create a new balance change feature if applicable (using newbalanceOrig and oldbalanceOrg)
if 'newbalanceOrig' in df.columns and 'oldbalanceOrg' in df.columns:
    df["new_balance_change"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
else:
    df["new_balance_change"] = 0

# Add a dummy transaction risk score (random value between 0 and 1)
df["txn_risk_score"] = np.random.uniform(0, 1, len(df))

# ============================ STEP 5: DATA PREPROCESSING FOR MACHINE LEARNING ============================ #

# Encode categorical features: 'type' and 'location'
for col in ['type', 'location']:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# Normalize numerical features
num_features = ['amount', 'avg_transaction_amt', 'transaction_count', 'amount_deviation', 
                'amount_to_balance_ratio', 'new_balance_change', 'txn_risk_score', 'transaction_velocity']
scaler = StandardScaler()
df[num_features] = scaler.fit_transform(df[num_features])

# ============================ STEP 6: TRAIN-TEST SPLIT ============================ #

# Define features (X) and target (y)
# Drop columns that are not used for modeling such as: isFraud (target), timestamp, nameOrig, nameDest, and ip_address
drop_cols = ['isFraud', 'timestamp', 'nameOrig', 'nameDest', 'ip_address']
X = df.drop(columns=drop_cols, errors='ignore')
y = df['isFraud']

# Split the dataset into training (80%) and testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# Optionally, save the processed dataset for later use
processed_file_path = "processed_fraud_data_for_10000.csv"
df.to_csv(processed_file_path, index=False)
print(f"Processed dataset saved to {processed_file_path}")
