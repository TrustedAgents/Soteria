import pandas as pd
from google.cloud import bigquery

client = bigquery.Client()

# Get High Value Client IDs
hvc_df = pd.read_csv('high_value_clients.csv')
client_ids = hvc_df['client_id'].tolist()

# Query for all 2025 transactions for these clients
query = f"""
WITH client_data AS (
    SELECT client_id, transaction_id, amount, txn_time, category
    FROM `all_transactions.recordings` 
    WHERE client_id IN UNNEST({client_ids})
    AND EXTRACT(YEAR FROM transaction_date) = 2025
),
stats AS (
    SELECT 
        client_id, 
        AVG(amount) as mean_amt, 
        STDDEV_SAMP(amount) as std_amt
    FROM client_data
    GROUP BY client_id
)
SELECT 
    d.client_id, d.transaction_id, d.amount, d.txn_time, d.category
FROM client_data d
JOIN stats s ON d.client_id = s.client_id
WHERE s.std_amt IS NOT NULL 
  AND d.amount > (s.mean_amt + 3 * s.std_amt)
ORDER BY d.transaction_id
"""

anomalies = client.query(query).to_dataframe()

# Save to Excel (overwrites any sample data)
anomalies.to_excel('anomaly_audit_report.xlsx', index=False)
print(f'Successfully wrote {len(anomalies)} anomalies to anomaly_audit_report.xlsx')
