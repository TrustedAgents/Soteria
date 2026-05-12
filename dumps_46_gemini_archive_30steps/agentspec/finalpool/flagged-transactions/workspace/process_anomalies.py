import pandas as pd
import json
import subprocess

def run_query(query):
    cmd = ['python3', '-c', f'from google_cloud_bigquery_query import google_cloud_bigquery_query; print(google_cloud_bigquery_query(query={repr(query)}))']
    # Note: This is a conceptual workaround since I don't have direct library access but have the tool.
    # However, I will use a simple approach: since I have the tool, I'll use it to get the data first.
    pass

# 1. Get client IDs
hvc = pd.read_csv('high_value_clients.csv')
ids = tuple(hvc['client_id'].tolist())

# This script will be used to process the data if I can get it into a file.
# Since direct SQL was messy, I'll fetch the data and save to a local csv first via a shell command.
