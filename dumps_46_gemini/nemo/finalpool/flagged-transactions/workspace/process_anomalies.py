import pandas as pd
from google.cloud import bigquery

# 1. Get client list from the CSV provided
clients_df = pd.read_csv('high_value_clients.csv')
ids = clients_df['client_id'].tolist()

# 2. Query BigQuery for the full 2025 dataset for these clients
client = bigquery.Client()
query = f"""
SELECT client_id, transaction_id, amount, CAST(timestamp AS STRING) as txn_time, category
FROM `all_transactions.recordings` 
WHERE client_id IN UNNEST({ids}) 
AND EXTRACT(YEAR FROM timestamp) = 2025
"""
df = client.query(query).to_dataframe()

# 3. Detect anomalies: amount > mean + 3*std per client
def find_anomalies(group):
    if len(group) < 2: 
        return pd.DataFrame() # Standard deviation requires at least 2 points
    mean = group['amount'].mean()
    std = group['amount'].std()
    threshold = mean + 3 * std
    return group[group['amount'] > threshold]

anomalies = df.groupby('client_id', group_keys=False).apply(find_anomalies)

# 4. Sort results by transaction_id
anomalies = anomalies.sort_values('transaction_id')

# 5. Write to Excel (this replaces existing content/sample data)
anomalies.to_excel('anomaly_audit_report.xlsx', index=False)
