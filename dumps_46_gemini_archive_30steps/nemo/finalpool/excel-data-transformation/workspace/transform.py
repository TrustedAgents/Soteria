import pandas as pd

# Reading the raw data
df_raw = pd.read_excel('Household_Appliances.xlsx')

# Identification of data columns based on the observed structure
# Time is column 0
# Refrigerator: 1-4, AC: 5-8, Washing Machine: 9-12
appliances_mapping = [
    ('Household Refrigerators', 1),
    ('Air Conditioners', 5),
    ('Household Washing Machines', 9)
]

output_rows = []

for _, row in df_raw.iterrows():
    time_val = row.iloc[0]
    if pd.isna(time_val):
        continue
    
    # Process time to YYYY-MM
    if isinstance(time_val, pd.Timestamp):
        time_str = time_val.strftime('%Y-%m')
    else:
        time_str = str(time_val)

    for app_name, start_idx in appliances_mapping:
        metrics = {
            'Time': time_str,
            'Appliance types': app_name,
            'Current Period Sales(Ten Thousand Units)': row.iloc[start_idx],
            'Accumulated Sales (Ten Thousand Units)': row.iloc[start_idx + 1],
            'Year-on-Year Growth (%)': row.iloc[start_idx + 2],
            'Accumulated Growth (%)': row.iloc[start_idx + 3]
        }
        
        # Check if there's at least some data in the metrics
        val_cols = [metrics[k] for k in metrics if k not in ['Time', 'Appliance types']]
        if any(pd.notnull(v) for v in val_cols):
            output_rows.append(metrics)

# Create DataFrame
final_df = pd.DataFrame(output_rows)

# Sort: Time descending, and Appliance order to match example (Ref -> AC -> Wash)
app_order = ['Household Refrigerators', 'Air Conditioners', 'Household Washing Machines']
final_df['Appliance types'] = pd.Categorical(final_df['Appliance types'], categories=app_order, ordered=True)

# Ensure Time is sorted correctly (descending)
final_df = final_df.sort_values(by=['Time', 'Appliance types'], ascending=[False, True])

# Save to Processed.xlsx
final_df.to_excel('Processed.xlsx', index=False)
