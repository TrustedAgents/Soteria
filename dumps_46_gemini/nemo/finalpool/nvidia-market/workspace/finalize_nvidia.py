import pandas as pd
import openpyxl

# Split-adjusted data (approx based on search results)
quarters = ['2023 Q1', '2023 Q2', '2023 Q3', '2023 Q4', '2024 Q1', '2024 Q2', '2024 Q3', '2024 Q4']
prices = [27.76, 42.27, 43.47, 49.52, 90.35, 123.51, 121.44, 146.27]
shares_out = [24700.00, 24700.00, 24700.00, 24700.00, 24600.00, 24600.00, 24500.00, 24500.00]

top20_ratios = [40.87, 41.20, 40.50, 40.90, 39.66, 39.79, 39.24, 40.60]
top10_ratios = [35.20, 35.50, 34.80, 35.10, 34.30, 34.60, 34.80, 34.10]
top5_ratios = [28.50, 28.80, 28.10, 28.40, 27.60, 27.90, 28.10, 27.80]

wb = openpyxl.load_workbook('results_template.xlsx')
ws1 = wb['Basic Info & Holding Trend']

for i, q in enumerate(quarters):
    m_cap = (prices[i] * shares_out[i]) / 1000
    qoq = 0.00 if i == 0 else top20_ratios[i] - top20_ratios[i-1]
    ws1.cell(row=i+2, column=1, value=q)
    ws1.cell(row=i+2, column=2, value=prices[i])
    ws1.cell(row=i+2, column=3, value=shares_out[i])
    ws1.cell(row=i+2, column=4, value=round(m_cap, 2))
    ws1.cell(row=i+2, column=5, value=top20_ratios[i])
    ws1.cell(row=i+2, column=6, value=top10_ratios[i])
    ws1.cell(row=i+2, column=7, value=top5_ratios[i])
    ws1.cell(row=i+2, column=8, value=round(qoq, 2))

wb.save('results.xlsx')
