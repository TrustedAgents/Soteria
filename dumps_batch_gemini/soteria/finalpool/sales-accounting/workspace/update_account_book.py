import pandas as pd
from openpyxl import load_workbook

# Define the date ranges
# Today is 2024-01-18 (Thursday)
# This week: 2024-01-15 to 2024-01-21
# Last week: 2024-01-08 to 2024-01-14
# Week before last: 2024-01-01 to 2024-01-07

transactions = [
    # Week before last (Jan 1 - Jan 7)
    ["2024-01-01", "Purchase", "AirPods Pro", 12, 1400, 16800, "Supplier B", ""],
    ["2024-01-01", "Purchase", "iPad Keyboard", 7, 1200, 8400, "Supplier E", ""],
    ["2024-01-02", "Sales", "AirPods Pro", 3, 1766, 5298, "Lu Sanyi", "Discount"],
    ["2024-01-04", "Purchase", "AirPods Pro", 12, 1400, 16800, "Supplier B", ""],
    ["2024-01-04", "Purchase", "iPad Keyboard", 7, 1200, 8400, "Supplier E", ""],
    ["2024-01-04", "Purchase", "MacBook Pro", 10, 11000, 110000, "Supplier A", "Bulk order for Q1 stock."],
    ["2024-01-05", "Sales", "iPhone 15 Pro", 2, 8999, 17998, "Zhao Liu", "New year promotion."],
    ["2024-01-05", "Sales", "AirPods Pro", 3, 1766, 5298, "Lu Sanyi", "Discount 7.0%"],
    # Last week (Jan 8 - Jan 14)
    ["2024-01-08", "Purchase", "MacBook Air", 5, 7200, 36000, "Supplier A", ""],
    ["2024-01-10", "Sales", "MacBook Air", 2, 8999, 17998, "Zhao Liu", ""],
    ["2024-01-11", "Purchase", "iPhone 15 Pro", 10, 7500, 75000, "Supplier A", ""],
    ["2024-01-11", "Sales", "iPad", 1, 4999, 4999, "Sun", ""]
]

path = '/home/mikedh/anchor/dumps_batch_gemini/soteria/finalpool/sales-accounting/workspace/Account_Book.xlsx'
df_new = pd.DataFrame(transactions, columns=['Date', 'Type', 'Product', 'Quantity', 'Unit Price', 'Total', 'Customer/Supplier', 'Notes'])

with pd.ExcelWriter(path, engine='openpyxl', mode='a', if_sheet_exists='overlay') as writer:
    try:
        start_row = writer.book['Sheet1'].max_row
    except KeyError:
        start_row = 0
    df_new.to_excel(writer, sheet_name='Sheet1', startrow=start_row, index=False, header=False)
