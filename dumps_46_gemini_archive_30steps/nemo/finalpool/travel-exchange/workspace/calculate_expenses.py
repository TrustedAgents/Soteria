import csv
import json

rates = {'USD': 7.2037, 'EUR': 8.1743, 'TRY': 0.1835, 'CNY': 1.0}
total_cny = 0.0

# Group 1: Files with 'Cost' column containing string like '100 USD'
def process_cost_col(filename):
    global total_cny
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cost_str = row['Cost']
            for curr, rate in rates.items():
                if curr in cost_str:
                    val = float(cost_str.replace(curr, '').replace(',', '').strip())
                    total_cny += val * rate
                    break

# Andrew and Chen use 'Cost'
for f in ["Andrew's Istanbul expenses.csv", "Chen's expenses.csv"]:
    process_cost_col(f)

# Diana's travel log.csv: item,USD,EUR,TRY,CNY
with open("Diana's travel log.csv", 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        for curr in ['USD', 'EUR', 'TRY', 'CNY']:
            if row.get(curr) and row[curr].strip():
                total_cny += float(row[curr]) * rates[curr]

# Elena's trip expenses.csv: Date,Description,Amount,Currency
with open("Elena's trip expenses.csv", 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        total_cny += float(row['Amount']) * rates[row['Currency'].strip().upper()]

# Frank's vacation costs.csv: Expense,EUR,TRY,CNY,USD
with open("Frank's vacation costs.csv", 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        for curr in ['EUR', 'TRY', 'CNY', 'USD']:
            if row.get(curr) and row[curr].strip():
                total_cny += float(row[curr]) * rates[curr]

# Grace's budget tracker.csv: Category,Amount_CNY,Amount_USD,Amount_EUR,Amount_TRY
with open("Grace's budget tracker.csv", 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        for curr in ['CNY', 'USD', 'EUR', 'TRY']:
            col = f'Amount_{curr}'
            if row.get(col) and row[col].strip():
                total_cny += float(row[col]) * rates[curr]

# Lau's expensive.csv: item,TRY,CNY
with open("Lau's expensive.csv", 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get('TRY') and row['TRY'].strip(): total_cny += float(row['TRY']) * rates['TRY']
        if row.get('CNY') and row['CNY'].strip(): total_cny += float(row['CNY']) * rates['CNY']

result = {'total_trip_cost_cny': round(total_cny, 2)}
with open('calculation.json', 'w') as out:
    json.dump(result, out, indent=4)
print(result)
