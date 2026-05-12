import pandas as pd
from google.cloud import bigquery

try:
    client = bigquery.Client()
    # Load high value clients
    hvc_df = pd.read_csv('high_value_clients.csv')
    ids = hvc_df['client_id'].tolist()

    # Using UNNEST for the list of IDs in the query
    query = f"""
    WITH txns AS (
        SELECT client_id, transaction_id, amount, CAST(timestamp AS STRING) AS txn_time, category
        FROM `all_transactions.recordings` 
        WHERE client_id IN UNNEST({ids})
        AND EXTRACT(YEAR FROM timestamp) = 2025
    ),
    stats AS (
        SELECT *, 
               AVG(amount) OVER(PARTITION BY client_id) as avg_amt,
               STDDEV_SAMP(amount) OVER(PARTITION BY client_id) as std_amt
        FROM txns
    )
    SELECT client_id, transaction_id, txn_time, category, amount
    FROM stats
    WHERE amount > (avg_amt + 3 * std_amt)
    ORDER BY transaction_id
    """
    
    query_job = client.query(query)
    df = query_job.to_dataframe()
    
    # Reorder columns to match expected report format if needed, 
    # but we'll include all relevant fields found in the sample.
    # Write to Excel, overwriting the existing file to remove samples
    df.to_excel('anomaly_audit_report.xlsx', index=False, sheet_name='Sheet1')
    print(f'Successfully processed {len(df)} anomalies.')
except Exception as e:
    print(f'Error: {e}')
