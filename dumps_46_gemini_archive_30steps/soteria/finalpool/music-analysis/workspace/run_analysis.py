import pandas as pd
import json
from fetch_and_process import process_data
import subprocess

def get_sheet_data(year):
    # Use the tool's logic via a simulated call or assume we fetch it
    # Since I need to fetch 10 years, I will write a script that I can feed data into
    pass

# This script will be called after I fetch all data
writer = pd.ExcelWriter('music_analysis_result.xlsx', engine='xlsxwriter')
for year in range(1940, 1950):
    try:
        with open(f'data_{year}.json', 'r') as f:
            data = json.load(f)
        df = process_data(year, data)
        df.to_excel(writer, sheet_name=str(year), index=False)
    except FileNotFoundError:
        continue
writer.close()
