import pandas as pd
import json
from final_processor import process_and_save
from google_sheet_read_spreadsheet import google_sheet_read_spreadsheet

# Since I cannot import the tool, I will use a script that I can pass the data to via a file
# I will fetch each year's data using the tool and save to data_YEAR.json

all_data = {}
years = ['1940', '1941', '1942', '1943', '1944', '1945', '1946', '1947', '1948', '1949']
for year in years:
    try:
        with open(f'data_{year}.json', 'r') as f:
            all_data[year] = json.load(f)
    except FileNotFoundError:
        continue

process_and_save(all_data)
