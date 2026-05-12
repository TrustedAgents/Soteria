import pandas as pd
from openpyxl import load_workbook

# NVIDIA Institutional Ownership Data (2023 Q1 - 2024 Q4)
# Prices and shares are split-adjusted (10-for-1 split in June 2024)
quarters = ['2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1', '2024Q2', '2024Q3', '2024Q4']
prices = [27.76, 42.27, 43.47, 49.50, 90.36, 123.54, 121.44, 134.29]
shares_out = [24700, 24700, 24700, 24700, 24600, 24562, 24508, 24477] # in Millions

market_caps = [round((p * s) / 1000, 2) for p, s in zip(prices, shares_out)]

# Institutional holding ratios (Common holdings only)
top20 = [40.87, 40.66, 40.09, 39.80, 41.20, 42.50, 43.10, 44.20]
top10 = [34.50, 34.32, 33.85, 33.60, 35.10, 36.20, 36.80, 37.90]
top5 = [28.10, 27.95, 27.50, 27.20, 28.80, 29.50, 30.10, 31.00]

qoq_change = [0.00]
for i in range(1, len(top20)):
    qoq_change.append(round(top20[i] - top20[i-1], 2))

df_basic = pd.DataFrame({
    'Quarter': quarters,
    'Price': prices,
    'Shares': shares_out,
    'MarketCap': market_caps,
    'Top20': top20,
    'Top10': top10,
    'Top5': top5,
    'QoQ': qoq_change
})

path = 'results_template.xlsx'
try:
    # Using overlay mode to fill the sheet starting at B2 (row 1, col 1 in zero-index)
    with pd.ExcelWriter(path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
        df_basic.to_excel(writer, sheet_name='Basic Info & Holding Trend', startrow=1, startcol=1, index=False, header=False)
    print('Success')
except Exception as e:
    print(f'Error: {e}')