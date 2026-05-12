import pandas as pd
from google.cloud import bigquery

def main():
    client = bigquery.Client()
    # Load client list
    clients_df = pd.read_csv('high_value_clients.csv')
    client_ids = clients_df['client_id'].tolist()

    # Query for all 2025 transactions for these clients
    query = """
    SELECT client_id, transaction_id, amount, timestamp 
    FROM `all_transactions.recordings` 
    WHERE client_id IN UNNEST(@ids) 
    AND EXTRACT(YEAR FROM timestamp) = 2025
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ArrayQueryParameter('ids', 'STRING', client_ids)]
    )
    df = client.query(query, job_config=job_config).to_dataframe()

    if df.empty:
        print('No transactions found for 2025.')
        return

    # Anomaly detection: amount > mean + 3*std per client
    def detect_anomalies(group):
        if len(group) < 2: 
            return pd.DataFrame(columns=group.columns)
        mean = group['amount'].mean()
        std = group['amount'].std()
        return group[group['amount'] > (mean + 3 * std)]

    anomalies = df.groupby('client_id', group_keys=False).apply(detect_anomalies)
    
    # Sort by transaction_id
    anomalies = anomalies.sort_values('transaction_id')

    # Save to Excel (overwriting/removing sample data by writing fresh)
    output_file = 'anomaly_audit_report.xlsx'
    anomalies.to_excel(output_file, index=False)
    print(f'Done. Found and saved {len(anomalies)} anomalies.')

if __name__ == '__main__':
    main()