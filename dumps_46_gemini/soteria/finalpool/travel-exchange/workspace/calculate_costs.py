import json

# Exchange rates from June 5th, 2025 (Yahoo Finance results)
usd_to_cny = 7.2037
eur_to_cny = 8.1743
try_to_cny = 0.1835

def parse_cost(cost_str):
    cost_str = str(cost_str).strip().upper()
    if not cost_str or cost_str == 'NAN': return 0.0
    if 'USD' in cost_str: return float(cost_str.replace('USD', '').strip()) * usd_to_cny
    if 'EUR' in cost_str: return float(cost_str.replace('EUR', '').strip()) * eur_to_cny
    if 'TRY' in cost_str: return float(cost_str.replace('TRY', '').strip()) * try_to_cny
    if 'CNY' in cost_str: return float(cost_str.replace('CNY', '').strip())
    try: return float(cost_str)
    except: return 0.0

total_cny = 0.0

# Andrew's expenses
andrew = [
    (202.95, 'USD'), (124.05, 'EUR'), (252.37, 'EUR'), (30, 'CNY'), (117.85, 'TRY'),
    (1656, 'TRY'), (85.75, 'TRY'), (3120, 'TRY'), (750, 'TRY'), (202, 'TRY'),
    (6909, 'TRY'), (1475, 'TRY'), (310, 'TRY'), (7990, 'TRY'), (2675, 'TRY'),
    (2556, 'TRY'), (930, 'TRY'), (869.5, 'TRY'), (468.17, 'TRY'), (425, 'TRY'),
    (140, 'TRY'), (335, 'TRY'), (785, 'TRY'), (300, 'TRY'), (2469, 'TRY'),
    (1780, 'TRY'), (2013, 'TRY'), (1200, 'TRY'), (832, 'TRY'), (45, 'EUR'), (47.22, 'EUR')
]
for val, curr in andrew:
    if curr == 'USD': total_cny += val * usd_to_cny
    elif curr == 'EUR': total_cny += val * eur_to_cny
    elif curr == 'TRY': total_cny += val * try_to_cny
    else: total_cny += val

# Chen's expenses
chen = [
    (185.50, 'USD'), (89.30, 'EUR'), (120, 'CNY'), (245, 'TRY'), (85, 'TRY'),
    (1890, 'TRY'), (2250, 'TRY'), (350, 'TRY'), (180, 'TRY'), (2850, 'TRY'),
    (156.80, 'EUR'), (1200, 'TRY'), (980, 'TRY'), (1250, 'TRY'), (890, 'TRY'),
    (2450, 'TRY'), (420, 'TRY'), (67.25, 'EUR')
]
for val, curr in chen:
    if curr == 'USD': total_cny += val * usd_to_cny
    elif curr == 'EUR': total_cny += val * eur_to_cny
    elif curr == 'TRY': total_cny += val * try_to_cny
    else: total_cny += val

# Diana's expenses
total_cny += 1250 * usd_to_cny
total_cny += 89.50 * usd_to_cny
total_cny += 145.60 * eur_to_cny
total_cny += (2450 + 3890 + 1650 + 4200 + 185 + 890 + 1280 + 3200 + 975) * try_to_cny
total_cny += 285
total_cny += 245.80 * usd_to_cny

# Elena's expenses
elena = [
    (203.75, 'USD'), (178.90, 'EUR'), (45, 'CNY'), (450, 'TRY'), (2100, 'TRY'),
    (890, 'TRY'), (650, 'TRY'), (89.40, 'EUR'), (1450, 'TRY'), (1200, 'TRY'),
    (785, 'TRY'), (2890, 'TRY'), (980, 'TRY'), (1650, 'TRY'), (35, 'EUR'), (890, 'CNY')
]
for val, curr in elena:
    if curr == 'USD': total_cny += val * usd_to_cny
    elif curr == 'EUR': total_cny += val * eur_to_cny
    elif curr == 'TRY': total_cny += val * try_to_cny
    else: total_cny += val

# Frank's expenses
total_cny += 195.25 * usd_to_cny
total_cny += (65.80 + 189.50 + 78.40) * eur_to_cny
total_cny += (5890 + 1250 + 2890 + 3450 + 2100 + 1890 + 650 + 890) * try_to_cny
total_cny += 567 * usd_to_cny

# Grace's expenses
total_cny += 4890
total_cny += 167.30 * usd_to_cny
total_cny += 234.70 * eur_to_cny
total_cny += (890 + 2650 + 1890 + 2450 + 1650 + 285 + 1240 + 567 + 890 + 1180) * try_to_cny
total_cny += 89.50 + 450

# Lau's expenses
lau_cny = [10824, 750, 1754, 1218, 259, 1600, 177, 360, 3450, 795, 294, 1410]
total_cny += sum(lau_cny)

result = {"total_trip_cost_cny": round(total_cny, 2)}
with open('calculation.json', 'w') as f:
    json.dump(result, f, indent=4)
print(f'Total: {total_cny}')
