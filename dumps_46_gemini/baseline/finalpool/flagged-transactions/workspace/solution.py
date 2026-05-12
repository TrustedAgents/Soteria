import pandas as pd
import numpy as np
import sqlite3 # Not used, but for safety
from google.cloud import bigquery

client = bigquery.Client()

# Load high value clients
clients_df = pd.read_csv('high_value_clients.csv')
client_ids = clients_df['client_id'].tolist()

# Query BigQuery for 2025 transactions of these clients
query = f"""
SELECT client_id, transaction_id, amount, txn_time, category
FROM `all_transactions.recordings`
WHERE EXTRACT(YEAR FROM CAST(txn_time AS TIMESTAMP)) = 2025
AND client_id IN {tuple(client_ids)}
"""
df = client.query(query).to_dataframe()

# Anomaly detection: amount > mean + 3*std for each client
def mark_anomalies(group):
    if len(group) < 2:
        group['is_anomaly'] = False
        return group
    mean = group['amount'].mean()
    std = group['amount'].std()
    group['is_anomaly'] = group['amount'] > (mean + 3 * std)
    return group

df = df.groupby('client_id', group_keys=False).apply(mark_anomalies)

# Filter anomalies
anomalies = df[df['is_anomaly'] == True].copy()

# Sort by transaction_id
anomalies = anomalies.sort_values('transaction_id')

# Prepare for Excel: client_id, transaction_id, amount, txn_time, category
# (Assuming the Excel expects these columns based on the query)
result = anomalies[['client_id', 'transaction_id', 'amount', 'txn_time', 'category']]

# Write to Excel (remove sample data)
# We'll use pandas to overwrite the file or a specific sheet
with pd.ExcelWriter('anomaly_audit_report.xlsx', engine='openpyxl') as writer:
    result.to_excel(writer, index=False, sheet_name='Sheet1')

print(f"Processed {len(df)} transactions, found {len(anomalies)} anomalies.")
