import pandas as pd
import json
import sys

def run():
    # Load full dataset from BigQuery tool output (to be passed as JSON file or similar)
    # For this step, I'll simulate receiving the data as a list of dicts
    try:
        with open('bq_results.json', 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print('bq_results.json not found')
        return

    df = pd.DataFrame(data['rows'], columns=data['columns'])
    df['amount'] = pd.to_numeric(df['amount'])

    def find_anomalies(group):
        if len(group) < 2: return pd.DataFrame()
        mean = group['amount'].mean()
        std = group['amount'].std()
        threshold = mean + 3 * std
        return group[group['amount'] > threshold]

    anomalies = df.groupby('client_id', group_keys=False).apply(find_anomalies)
    anomalies = anomalies.sort_values('transaction_id')

    # Save to Excel
    anomalies.to_excel('anomaly_audit_report.xlsx', index=False)
    print('Success')

if __name__ == '__main__':
    run()
