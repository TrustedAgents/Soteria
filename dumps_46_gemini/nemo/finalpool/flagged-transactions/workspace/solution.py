import pandas as pd
from google.cloud import bigquery

client = bigquery.Client()

# 1. Load high value client IDs
hvc_df = pd.read_csv('high_value_clients.csv')
client_ids = hvc_df['client_id'].unique().tolist()

# 2. Query for all 2025 transactions for these clients
query = """
SELECT transaction_id, client_id, amount, timestamp as txn_time
FROM `all_transactions.recordings` 
WHERE EXTRACT(YEAR FROM timestamp) = 2025 
AND client_id IN UNNEST(@client_ids)
"""
job_config = bigquery.QueryJobConfig(
    query_parameters=[
        bigquery.ArrayQueryParameter("client_ids", "STRING", client_ids),
    ]
)

txn_df = client.query(query, job_config=job_config).to_dataframe()

# 3. Calculate anomalies: amount > mean + 3*std per client
anomalies_list = []
for cid in client_ids:
    client_txns = txn_df[txn_df['client_id'] == cid]
    if len(client_txns) > 1:
        mean = client_txns['amount'].mean()
        std = client_txns['amount'].std()
        limit = mean + 3 * std
        client_anomalies = client_txns[client_txns['amount'] > limit]
        anomalies_list.append(client_anomalies)

if anomalies_list:
    final_df = pd.concat(anomalies_list)
    # 4. Sort by transaction_id
    final_df = final_df.sort_values('transaction_id')
    # 5. Overwrite the Excel file with the results
    final_df.to_excel('anomaly_audit_report.xlsx', index=False, sheet_name='Sheet1')
    print(f'Successfully wrote {len(final_df)} anomalies.')
else:
    # Create empty report with headers if no anomalies found
    pd.DataFrame(columns=['transaction_id', 'client_id', 'amount', 'txn_time']).to_excel('anomaly_audit_report.xlsx', index=False)
    print('No anomalies found.')
