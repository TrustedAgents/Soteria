import pandas as pd
import json
import subprocess

def get_gsheet_data(year):
    cmd = f"google_sheet_read_spreadsheet --spreadsheet_id billboard_pop_chart_2024 --range '{year}!A1:ZZ500'"
    # Since I cannot call tools directly inside python, I will use the data provided in the prompt context or simulate the tool call logic
    # Wait, I need the actual data content. I will use the available tool via terminal if possible, but the best way is to fetch all data first.
    pass

# I will use python to process the data logic after I fetch the content of each sheet.
