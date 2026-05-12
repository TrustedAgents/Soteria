import json
import pandas as pd
from google_cloud_bigquery_query import google_cloud_bigquery_query

query = """
WITH client_data AS (
    SELECT client_id, transaction_id, amount, txn_time, category
    FROM `all_transactions.recordings` 
    WHERE client_id IN ('client_0001', 'client_0002', 'client_0003', 'client_0004', 'client_0005', 'client_0006', 'client_0007', 'client_0008', 'client_0009', 'client_0010', 'client_0011', 'client_0012', 'client_0013', 'client_0014', 'client_0015', 'client_0016', 'client_0017', 'client_0018', 'client_0019', 'client_0020')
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
WHERE d.amount > (s.mean_amt + 3 * s.std_amt)
ORDER BY d.transaction_id
"""

result = google_cloud_bigquery_query(query=query)
if 'rows' in result:
    df = pd.DataFrame(result['rows'], columns=result['columns'])
    df.to_excel('anomaly_audit_report.xlsx', index=False)
    print(f'Successfully wrote {len(df)} records')
