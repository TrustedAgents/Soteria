import pandas as pd

# Load data
m_df = pd.read_excel('Market_Data.xlsx', sheet_name='Market_Data')
meth_df = pd.read_excel('Market_Data.xlsx', sheet_name='Methodology')

# Get segments in order, excluding 'Total'
segments = [str(s).strip() for s in meth_df['Segment'].tolist() if pd.notnull(s) and str(s).strip() != 'Total']

# Calculate growth rates 2015-2024
results = []
for year in range(2015, 2025):
    row = {'Year': int(year)}
    for seg in segments:
        curr = m_df.loc[m_df['Year'] == year, seg].values[0]
        prev = m_df.loc[m_df['Year'] == year - 1, seg].values[0]
        # Calculation: ((Current / Previous) - 1) * 100
        row[seg] = round(((float(curr) / float(prev)) - 1) * 100, 1)
    results.append(row)

# Create output dataframe with correct column order
output_df = pd.DataFrame(results, columns=['Year'] + segments)
output_df.to_excel('segment_growth_rates.xlsx', index=False)
print('Success')
