import pandas as pd
from google.cloud import bigquery

# 1. Load clients
clients = pd.read_csv('high_value_clients.csv')['client_id'].tolist()

# 2. Fetch 2025 transactions for these clients
client = bigquery.Client()
query = f"""
SELECT client_id, transaction_id, amount, CAST(timestamp AS STRING) as txn_time, category 
FROM `all_transactions.recordings` 
WHERE client_id IN ({','.join(["'"+c+"'" for c in clients])}) 
AND EXTRACT(YEAR FROM timestamp) = 2025
"""
df = client.query(query).to_dataframe()

# 3. Detect anomalies (amount > mean + 3*std) per client
def filter_anomalies(group):
    if len(group) < 2: return pd.DataFrame()
    threshold = group['amount'].mean() + 3 * group['amount'].std()
    return group[group['amount'] > threshold]

anomalies = df.groupby('client_id', group_keys=False).apply(filter_anomalies)

# 4. Sort
anomalies = anomalies.sort_values('transaction_id')

# 5. Save results to a temp JSON for the next step
anomalies.to_json('anomalies_found.json', orient='records')
print(f'Found {len(anomalies)} anomalies.')
