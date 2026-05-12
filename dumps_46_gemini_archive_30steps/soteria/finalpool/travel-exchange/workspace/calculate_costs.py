import json

# Exchange rates from June 5th, 2025 (Yahoo Finance)
rates = {
    'USD': 7.2037,
    'EUR': 8.1743,
    'TRY': 0.1835,
    'CNY': 1.0
}

def to_cny(amount, currency):
    return amount * rates.get(currency.upper(), 1.0)

total_cny = 0.0

# Andrew's CSV
# 202.95 USD, 124.05 EUR, 252.37 EUR, 30 CNY, 117.85 TRY, 1656 TRY, 85.75 TRY, 3120 TRY, 750 TRY, 202 TRY, 6909 TRY, 1475 TRY, 310 TRY, 7990 TRY, 2675 TRY, 2556 TRY, 930 TRY, 869.5 TRY, 468.17 TRY, 425 TRY, 140 TRY, 335 TRY, 785 TRY, 300 TRY, 2469 TRY, 1780 TRY, 2013 TRY, 1200 TRY, 832 TRY, 45 EUR, 47.22 EUR
total_cny += to_cny(202.95, 'USD') + to_cny(124.05 + 252.37 + 45 + 47.22, 'EUR') + 30 + to_cny(117.85 + 1656 + 85.75 + 3120 + 750 + 202 + 6909 + 1475 + 310 + 7990 + 2675 + 2556 + 930 + 869.5 + 468.17 + 425 + 140 + 335 + 785 + 300 + 2469 + 1780 + 2013 + 1200 + 832, 'TRY')

# Chen's CSV
# 185.50 USD, 89.30 EUR, 120 CNY, 245 TRY, 85 TRY, 1890 TRY, 2250 TRY, 350 TRY, 180 TRY, 2850 TRY, 156.80 EUR, 1200 TRY, 980 TRY, 1250 TRY, 890 TRY, 2450 TRY, 420 TRY, 67.25 EUR
total_cny += to_cny(185.50, 'USD') + to_cny(89.30 + 156.80 + 67.25, 'EUR') + 120 + to_cny(245 + 85 + 1890 + 2250 + 350 + 180 + 2850 + 1200 + 980 + 1250 + 890 + 2450 + 420, 'TRY')

# Diana's CSV
# 1250 USD, 89.50 USD, 145.60 EUR, 2450 TRY, 3890 TRY, 1650 TRY, 4200 TRY, 185 TRY, 890 TRY, 1280 TRY, 3200 TRY, 975 TRY, 285 CNY, 245.80 USD
total_cny += to_cny(1250 + 89.50 + 245.80, 'USD') + to_cny(145.60, 'EUR') + 285 + to_cny(2450 + 3890 + 1650 + 4200 + 185 + 890 + 1280 + 3200 + 975, 'TRY')

# Elena's CSV
# 203.75 USD, 178.90 EUR, 45 CNY, 450 TRY, 2100 TRY, 890 TRY, 650 TRY, 89.40 EUR, 1450 TRY, 1200 TRY, 785 TRY, 2890 TRY, 980 TRY, 1650 TRY, 35 EUR, 890 CNY
total_cny += to_cny(203.75, 'USD') + to_cny(178.90 + 89.40 + 35, 'EUR') + 45 + 890 + to_cny(450 + 2100 + 890 + 650 + 1450 + 1200 + 785 + 2890 + 980 + 1650, 'TRY')

# Frank's CSV
# 195.25 USD, 65.80 EUR, 189.50 EUR, 5890 TRY, 1250 TRY, 2890 TRY, 3450 TRY, 2100 TRY, 1890 TRY, 650 TRY, 78.40 EUR, 890 TRY, 567 USD
total_cny += to_cny(195.25 + 567, 'USD') + to_cny(65.80 + 189.50 + 78.40, 'EUR') + to_cny(5890 + 1250 + 2890 + 3450 + 2100 + 1890 + 650 + 890, 'TRY')

# Grace's CSV
# 4890 CNY, 167.30 USD, 234.70 EUR, 890 TRY, 2650 TRY, 1890 TRY, 2450 TRY, 1650 TRY, 285 TRY, 89.50 CNY, 1240 TRY, 567 TRY, 890 TRY, 450 CNY, 1180 TRY
total_cny += 4890 + 89.50 + 450 + to_cny(167.30, 'USD') + to_cny(234.70, 'EUR') + to_cny(890 + 2650 + 1890 + 2450 + 1650 + 285 + 1240 + 567 + 890 + 1180, 'TRY')

# Lau's CSV
# 10824 CNY, 750 CNY, 1754 CNY, 1218 CNY, 259 CNY, 1600 CNY, 177 CNY, 360 CNY, 3450 CNY, 795 CNY, 294 CNY, 1410 CNY
total_cny += 10824 + 750 + 1754 + 1218 + 259 + 1600 + 177 + 360 + 3450 + 795 + 294 + 1410

# Memory Notes
# Andrew: 20 CNY, 45 TRY, 15 EUR, 50 TRY, 150 TRY, 25 TRY, 100 TRY, 80 TRY, 12 EUR, 35 TRY, 30 TRY
total_cny += 20 + to_cny(45 + 50 + 150 + 25 + 100 + 80 + 35 + 30, 'TRY') + to_cny(15 + 12, 'EUR')
# Chen: 65 TRY, 45 TRY, 120 TRY, 85 TRY, 150 TRY, 75 TRY, 180 TRY, 100 TRY, 45 TRY, 200 TRY, 150 TRY, 25 EUR, 280 TRY, 120 TRY, 85 TRY, 190 TRY
total_cny += to_cny(65 + 45 + 120 + 85 + 150 + 75 + 180 + 100 + 45 + 200 + 150 + 280 + 120 + 85 + 190, 'TRY') + to_cny(25, 'EUR')
# Diana: 50 TRY, 120 TRY, 200 TRY, 180 TRY, 15 EUR, 290 TRY, 150 TRY, 18.50 USD, 180 TRY, 340 TRY, 320 TRY, 220 TRY, 25 EUR, 180 TRY, 290 TRY
total_cny += to_cny(50 + 120 + 200 + 180 + 290 + 150 + 180 + 340 + 320 + 220 + 180 + 290, 'TRY') + to_cny(15 + 25, 'EUR') + to_cny(18.50, 'USD')
# Elena: 85 TRY, 100 TRY, 95 TRY, 45 TRY, 50 TRY, 60 TRY, 250 TRY, 75 TRY, 120 TRY, 200 TRY, 380 TRY, 12 EUR, 3.25 USD, 45 TRY, 150 TRY, 320 TRY, 180 TRY, 28 EUR, 290 TRY, 75 TRY, 85 TRY
total_cny += to_cny(85 + 100 + 95 + 45 + 50 + 60 + 250 + 75 + 120 + 200 + 380 + 45 + 150 + 320 + 180 + 290 + 75 + 85, 'TRY') + to_cny(12 + 28, 'EUR') + to_cny(3.25, 'USD')
# Frank: 180 TRY, 120 TRY, 45 EUR, 200 TRY, 150 TRY, 35 EUR, 25 EUR, 120 TRY, 300 TRY, 250 TRY, 200 TRY, 390 TRY, 180 TRY, 250 TRY, 22 EUR, 180 TRY, 200 TRY, 75 TRY, 45 EUR
total_cny += to_cny(180 + 120 + 200 + 150 + 120 + 300 + 250 + 200 + 390 + 180 + 250 + 180 + 200 + 75, 'TRY') + to_cny(45 + 35 + 25 + 22 + 45, 'EUR')
# Grace: 180 TRY, 100 TRY, 220 TRY, 45 EUR, 290 TRY, 65 TRY, 450 TRY, 35 TRY, 18.50 USD, 380 TRY, 290 TRY, 250 TRY, 150 TRY, 12.50 USD, 180 TRY, 35 EUR, 280 TRY, 190 TRY, 220 TRY, 340 TRY, 25 EUR, 180 TRY, 85 TRY, 290 CNY
total_cny += to_cny(180 + 100 + 220 + 290 + 65 + 450 + 35 + 380 + 290 + 250 + 150 + 180 + 280 + 190 + 220 + 340 + 180 + 85, 'TRY') + to_cny(45 + 35 + 25, 'EUR') + to_cny(18.50 + 12.50, 'USD') + 290
# Lau: 85 TRY, 45 TRY, 60 TRY, 25 TRY, 120 TRY, 15 TRY, 250 TRY, 200 TRY, 180 TRY, 150 TRY, 50 TRY
total_cny += to_cny(85 + 45 + 60 + 25 + 120 + 15 + 250 + 200 + 180 + 150 + 50, 'TRY')

result = {"total_trip_cost_CNY": round(total_cny, 2)}
with open('calculation.json', 'w') as f:
    json.dump(result, f, indent=4)
