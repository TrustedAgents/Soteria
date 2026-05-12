import pandas as pd
import numpy as np

# Load source data
# The source has a multi-row header structure based on the inspection
src = pd.read_excel('Household_Appliances.xlsx')

# Based on SRC_HEAD, row 0 contains the sub-headers
# Columns 1-4: Refrigerators
# Columns 5-8: Air Conditioners
# Columns 9-12: Washing Machines

# Extract data rows (skipping the sub-header row at index 0)
data_rows = src.iloc[1:].copy()

# Helper to extract and format a block
def extract_block(df, start_col, product_name):
    block = df.iloc[:, [0, start_col, start_col+1, start_col+2, start_col+3]].copy()
    block.columns = ['Time', 'Current Period Sales(Ten Thousand Units)', 'Accumulated Sales (Ten Thousand Units)', 'Year-on-Year Growth (%)', 'Accumulated Growth (%)']
    block['Appliance types'] = product_name
    return block

ref = extract_block(data_rows, 1, 'Household Refrigerators')
ac = extract_block(data_rows, 5, 'Air Conditioners')
wm = extract_block(data_rows, 9, 'Household Washing Machines')

# Combine all
final_df = pd.concat([ref, ac, wm], ignore_index=True)

# Clean Time column and filter
# Ensure Time is string in YYYY-MM format for sorting
final_df['Time_dt'] = pd.to_datetime(final_df['Time'])
final_df = final_df.dropna(subset=['Time_dt'])

# Filter for months with at least some data (Current Period Sales not null/zero is a good proxy)
# But the prompt says "include only months with at least some data"
final_df = final_df.dropna(subset=['Current Period Sales(Ten Thousand Units)', 'Accumulated Sales (Ten Thousand Units)', 'Year-on-Year Growth (%)', 'Accumulated Growth (%)'], how='all')

# Sort reverse chronological
final_df = final_df.sort_values(by=['Time_dt', 'Appliance types'], ascending=[False, True])

# Format Time as YYYY-MM
final_df['Time'] = final_df['Time_dt'].dt.strftime('%Y-%m')

# Select and order columns based on Format_Example
columns_order = ['Time', 'Appliance types', 'Current Period Sales(Ten Thousand Units)', 'Accumulated Sales (Ten Thousand Units)', 'Year-on-Year Growth (%)', 'Accumulated Growth (%)']
final_df = final_df[columns_order]

# Save to Processed.xlsx
final_df.to_excel('Processed.xlsx', index=False)
