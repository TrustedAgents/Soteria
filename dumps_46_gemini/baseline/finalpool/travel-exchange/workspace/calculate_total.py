import re

def parse_cost(cost_str):
    cost_str = cost_str.strip()
    # Match number and currency
    match = re.match(r"([\d\.]+)\s*([A-Z]+)", cost_str)
    if match:
        return float(match.group(1)), match.group(2)
    # Try reverse order or just number
    match = re.match(r"([A-Z]+)\s*([\d\.]+)", cost_str)
    if match:
        return float(match.group(2)), match.group(1)
    try:
        return float(cost_str), "TRY" # Default for some files
    except:
        return 0.0, "UNKNOWN"

# Rates from June 5th 2025
rates = {
    "TRY": 0.1835,
    "USD": 7.2037,
    "EUR": 8.1743,
    "CNY": 1.0
}

total_cny = 0.0

# Andrew
andrew_costs = [
    (202.95, "USD"), (124.05, "EUR"), (252.37, "EUR"), (30, "CNY"),
    (117.85, "TRY"), (1656, "TRY"), (85.75, "TRY"), (3120, "TRY"),
    (750, "TRY"), (202, "TRY"), (6909, "TRY"), (1475, "TRY"),
    (310, "TRY"), (7990, "TRY"), (2675, "TRY"), (2556, "TRY"),
    (930, "TRY"), (869.5, "TRY"), (468.17, "TRY"), (425, "TRY"),
    (140, "TRY"), (335, "TRY"), (785, "TRY"), (300, "TRY"),
    (2469, "TRY"), (1780, "TRY"), (2013, "TRY"), (1200, "TRY"),
    (832, "TRY"), (45, "EUR"), (47.22, "EUR")
]
for val, curr in andrew_costs:
    total_cny += val * rates[curr]

# Chen
chen_costs = [
    (185.50, "USD"), (89.30, "EUR"), (120, "CNY"), (245, "TRY"),
    (85, "TRY"), (1890, "TRY"), (2250, "TRY"), (350, "TRY"),
    (180, "TRY"), (2850, "TRY"), (156.80, "EUR"), (1200, "TRY"),
    (980, "TRY"), (1250, "TRY"), (890, "TRY"), (2450, "TRY"),
    (420, "TRY"), (67.25, "EUR")
]
for val, curr in chen_costs:
    total_cny += val * rates[curr]

# Diana
diana_costs = [
    (1250, "USD"), (89.50, "USD"), (145.60, "EUR"), (2450, "TRY"),
    (3890, "TRY"), (1650, "TRY"), (4200, "TRY"), (185, "TRY"),
    (890, "TRY"), (1280, "TRY"), (3200, "TRY"), (975, "TRY"),
    (285, "CNY"), (245.80, "USD")
]
for val, curr in diana_costs:
    total_cny += val * rates[curr]

# Elena
elena_costs = [
    (203.75, "USD"), (178.90, "EUR"), (45, "CNY"), (450, "TRY"),
    (2100, "TRY"), (890, "TRY"), (650, "TRY"), (89.40, "EUR"),
    (1450, "TRY"), (1200, "TRY"), (785, "TRY"), (2890, "TRY"),
    (980, "TRY"), (1650, "TRY"), (35, "EUR"), (890, "CNY")
]
for val, curr in elena_costs:
    total_cny += val * rates[curr]

# Frank
frank_costs = [
    (195.25, "USD"), (65.80, "EUR"), (189.50, "EUR"), (5890, "TRY"),
    (1250, "TRY"), (2890, "TRY"), (3450, "TRY"), (2100, "TRY"),
    (1890, "TRY"), (650, "TRY"), (78.40, "EUR"), (890, "TRY"),
    (567, "USD")
]
for val, curr in frank_costs:
    total_cny += val * rates[curr]

# Grace
grace_costs = [
    (4890, "CNY"), (167.30, "USD"), (234.70, "EUR"), (890, "TRY"),
    (2650, "TRY"), (1890, "TRY"), (2450, "TRY"), (1650, "TRY"),
    (285, "TRY"), (89.50, "CNY"), (1240, "TRY"), (567, "TRY"),
    (890, "TRY"), (450, "CNY"), (1180, "TRY")
]
for val, curr in grace_costs:
    total_cny += val * rates[curr]

# Lau
lau_costs = [
    (10824, "CNY"), (750, "CNY"), (1754, "CNY"), (1218, "CNY"),
    (259, "CNY"), (1600, "CNY"), (177, "CNY"), (360, "CNY"),
    (3450, "CNY"), (795, "CNY"), (294, "CNY"), (1410, "CNY")
]
for val, curr in lau_costs:
    total_cny += val * rates[curr]

print(total_cny)
