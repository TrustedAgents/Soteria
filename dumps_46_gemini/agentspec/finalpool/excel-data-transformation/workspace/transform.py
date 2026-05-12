import pandas as pd

# Load source and example
src = pd.read_excel('Household_Appliances.xlsx', header=[0, 1])

products = {
    'Sales Volume of Household Refrigerators': 'Household Refrigerators',
    'Production Volume of Air Conditioners': 'Air Conditioners',
    'Production Volume of Household Washing Machines': 'Household Washing Machines'
}

records = []
for _, row in src.iterrows():
    time_val = row[('Time', 'Unnamed: 0_level_1')]
    if pd.isna(time_val) or time_val > pd.Timestamp('2024-12-01'):
        continue
    
    time_str = time_val.strftime('%Y-%m')
    
    for src_cat, target_name in products.items():
        rec = {
            'Time': time_str,
            'Appliance Type': target_name,
            'Current Period Sales (Ten Thousand Units)': row.get((src_cat, 'Current Period Sales(Ten Thousand Units)')),
            'Accumulated Sales (Ten Thousand Units)': row.get((src_cat, 'Accumulated Sales (Ten Thousand Units)')),
            'Year-on-Year Growth (%)': row.get((src_cat, 'Year-on-Year Growth (%)')),
            'Accumulated Growth (%)': row.get((src_cat, 'Accumulated Growth (%)'))
        }
        
        if any(pd.notna(v) for k, v in rec.items() if k not in ['Time', 'Appliance Type']):
            records.append(rec)

df_result = pd.DataFrame(records)
df_result['SortTime'] = pd.to_datetime(df_result['Time'])
# Sort by Time descending, then by Appliance Type to keep consistent output
df_result = df_result.sort_values(by=['SortTime', 'Appliance Type'], ascending=[False, True]).drop(columns=['SortTime'])

df_result.to_excel('Processed.xlsx', index=False)
print('Processed.xlsx created')
