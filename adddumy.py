import pandas as pd
import random
from datetime import datetime, timedelta
import ipaddress

def generate_timestamp(step):
    """Generate realistic timestamps based on step number"""
    base_date = datetime(2024, 1, 1)  # Starting from January 1, 2024
    # Each step represents 5 minutes
    timestamp = base_date + timedelta(minutes=5 * step)
    return timestamp

def generate_ip_address(customer_id):
    """Generate consistent IP addresses for each customer"""
    # Create deterministic but random-looking IPs based on customer ID
    random.seed(hash(customer_id))
    
    # Generate IPs from different common ranges
    ip_ranges = [
        ('192.168.', 24),  # Internal network
        ('10.', 24),       # Internal network
        ('172.16.', 24),   # Internal network
        ('98.', 24),       # External network
        ('64.', 24)        # External network
    ]
    
    base_range = random.choice(ip_ranges)
    third_octet = random.randint(0, 255)
    fourth_octet = random.randint(0, 255)
    
    return f"{base_range[0]}{third_octet}.{fourth_octet}"

def generate_user_history(df):
    """Generate user-specific transaction history features"""
    # Initialize empty columns in the original dataframe
    df['txn_count_24h'] = 0
    df['avg_amount_7d'] = 0.0
    df['txn_frequency'] = 0.0
    df['days_since_last_txn'] = 0
    
    # Calculate rolling statistics for each user
    for name in df['nameOrig'].unique():
        user_mask = df['nameOrig'] == name
        
        # Past transaction counts (last 24 hours)
        df.loc[user_mask, 'txn_count_24h'] = random.randint(1, 10)
        
        # Average transaction amount (last 7 days)
        avg_amount = df.loc[user_mask, 'amount'].mean()
        df.loc[user_mask, 'avg_amount_7d'] = round(
            avg_amount * random.uniform(0.8, 1.2), 2
        )
        
        # Transaction frequency (transactions per day)
        df.loc[user_mask, 'txn_frequency'] = round(
            random.uniform(0.5, 5), 2
        )
        
        # Days since last transaction
        df.loc[user_mask, 'days_since_last_txn'] = random.randint(0, 30)
    
    return df

def add_dummy_features(df):
    """Add all dummy features to the dataset"""
    # Copy the dataframe to avoid modifying the original
    enhanced_df = df.copy()
    
    # 1. Add timestamps
    enhanced_df['timestamp'] = enhanced_df['step'].apply(generate_timestamp)
    
    # 2. Add IP addresses
    enhanced_df['ip_address'] = enhanced_df['nameOrig'].apply(generate_ip_address)
    
    # 3. Add user history features
    enhanced_df = generate_user_history(enhanced_df)
    
    return enhanced_df

# Read the input CSV
df = pd.read_csv('fraud.csv')

# Add the dummy features
enhanced_df = add_dummy_features(df)

# Save to CSV
output_filename = 'enhanced_fraud_dataset_big.csv'
enhanced_df.to_csv(output_filename, index=False)

