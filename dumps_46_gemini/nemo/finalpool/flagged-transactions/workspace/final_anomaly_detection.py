import pandas as pd
from google.cloud import bigquery

# 1. Load clients
clients_df = pd.read_csv('high_value_clients.csv')
client_ids = clients_df['client_id'].tolist()

# 2. Setup BigQuery
bq_client = bigquery.Client()
query = f'''
WITH base AS (
    SELECT client_id, transaction_id, amount, CAST(timestamp AS STRING) as txn_time, category 
    FROM `all_transactions.recordings` 
    WHERE client_id IN UNNEST({client_ids}) 
    AND EXTRACT(YEAR FROM timestamp) = 2025
),
stats AS (
    SELECT *, 
           AVG(amount) OVER(PARTITION BY client_id) as mean_amt, 
           STDDEV_SAMP(amount) OVER(PARTITION BY client_id) as std_amt
    FROM base
)
SELECT client_id, transaction_id, amount, txn_time, category 
FROM stats 
WHERE amount > (mean_amt + 3 * std_amt)
ORDER BY transaction_id
'''

df = bq_client.query(query).to_dataframe()

# 3. Write to Excel (overwrites to remove sample data)
with pd.ExcelWriter('anomaly_audit_report.xlsx', engine='openpyxl') as writer:
    df.to_excel(writer, index=False, sheet_name='Sheet1')

print(f'Successfully wrote {len(df)} anomalies.')
