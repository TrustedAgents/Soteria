import pandas as pd
import json

# Load the data
input_df = pd.read_excel('Household_Appliances.xlsx')

# Define the mapping of columns
# The input has columns like: 'Household Refrigerators Current Period Sales(Ten Thousand Units)'
# The output needs: 'Time', 'Appliance types', 'Current Period Sales(Ten Thousand Units)', etc.

appliances = ['Household Refrigerators', 'Air Conditioners', 'Washing Machines']
metrics = [
    'Current Period Sales(Ten Thousand Units)',
    'Accumulated Sales (Ten Thousand Units)',
    'Year-on-Year Growth (%)',
    'Accumulated Growth (%)'
]

rows = []
for _, row in input_df.iterrows():
    time = row['Time']
    for app in appliances:
        new_row = {'Time': time, 'Appliance types': app}
        has_data = False
        for metric in metrics:
            # Construct the column name used in the input file
            # Note: The input file names might have slight variations or spaces
            col_name = f"{app} {metric}"
            val = row.get(col_name)
            new_row[metric] = val
            if pd.notna(val):
                has_data = True
        if has_data:
            rows.append(new_row)

# Create DataFrame
df_out = pd.DataFrame(rows)

# Sort by Time descending
df_out = df_out.sort_values(by='Time', ascending=False)

# Save to Excel
df_out.to_excel('Processed.xlsx', index=False)
