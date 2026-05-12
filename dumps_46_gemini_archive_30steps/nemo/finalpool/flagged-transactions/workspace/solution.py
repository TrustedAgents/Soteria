import pandas as pd
from google.cloud import bigquery
import os

client_bq = bigquery.Client()

# 1. Get client IDs
clients_df = pd.read_csv('high_value_clients.csv')
client_ids = clients_df['client_id'].tolist()

# 2. Fetch all 2025 transactions for these clients
# Based on earlier BQ tool outputs, valid columns are client_id, transaction_id, amount, and timestamp
query = """
SELECT client_id, transaction_id, amount, timestamp 
FROM `all_transactions.recordings` 
WHERE client_id IN UNNEST(@ids) 
AND EXTRACT(YEAR FROM timestamp) = 2025
"""
job_config = bigquery.QueryJobConfig(
    query_parameters=[
        bigquery.ArrayQueryParameter("ids", "STRING", client_ids),
    ]
)
df = client_bq.query(query, job_config=job_config).to_dataframe()

# 3. Detect anomalies per client (amount > mean + 3*std)
def detect_anomalies(group):
    if len(group) < 2:
        return pd.DataFrame(columns=group.columns)
    mean = group['amount'].mean()
    std = group['amount'].std()
    threshold = mean + 3 * std
    return group[group['amount'] > threshold]

anomalies = df.groupby('client_id', group_keys=False).apply(detect_anomalies)

# 4. Sort by transaction_id
anomalies = anomalies.sort_values(by='transaction_id')

# 5. Write to Excel (overwrites sample data)
anomalies.to_excel('anomaly_audit_report.xlsx', index=False)
print(f'Processed {len(anomalies)} anomalies.')
