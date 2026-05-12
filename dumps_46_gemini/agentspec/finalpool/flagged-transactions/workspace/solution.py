import pandas as pd
from google.cloud import bigquery

client = bigquery.Client()

# 1. Load high value client IDs
hvc = pd.read_csv('high_value_clients.csv')
client_ids = hvc['client_id'].tolist()

# 2. Query all 2025 transactions for these clients
query = f"""
SELECT client_id, transaction_id, amount, txn_time, category
FROM `all_transactions.recordings` 
WHERE client_id IN UNNEST({client_ids})
AND EXTRACT(YEAR FROM txn_time) = 2025
"""
df = client.query(query).to_dataframe()

# 3. Anomaly Detection: amount > mean + 3*std per client
def mark_anomalies(group):
    mean = group['amount'].mean()
    std = group['amount'].std()
    threshold = mean + 3 * std
    group['is_anomaly'] = group['amount'] > threshold
    return group

processed_df = df.groupby('client_id', group_keys=False).apply(mark_anomalies)

# 4. Sort by transaction_id
processed_df = processed_df.sort_values('transaction_id')

# 5. Write to Excel (overwrite/remove sample data)
processed_df.to_excel('anomaly_audit_report.xlsx', index=False)
