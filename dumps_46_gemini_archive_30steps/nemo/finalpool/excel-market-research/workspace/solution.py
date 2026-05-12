import pandas as pd

market_df = pd.read_excel('Market_Data.xlsx', sheet_name='Market_Data')
meth_df = pd.read_excel('Market_Data.xlsx', sheet_name='Methodology')

segments = [s for s in meth_df['Segment'].tolist() if str(s).strip() != 'Total']

growth_data = {'Year': list(range(2015, 2025))}

for segment in segments:
    rates = []
    for year in range(2015, 2025):
        # Get values for current and previous year
        val_curr = market_df.loc[market_df['Year'] == year, segment].values[0]
        val_prev = market_df.loc[market_df['Year'] == year - 1, segment].values[0]
        
        # Calculate YoY growth rate % rounded to 1 decimal
        rate = round(((val_curr / val_prev) - 1) * 100, 1)
        rates.append(rate)
    growth_data[segment] = rates

pd.DataFrame(growth_data).to_excel('segment_growth_rates.xlsx', index=False)
