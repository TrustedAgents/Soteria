import pandas as pd
import numpy as np

xls = pd.ExcelFile('Market_Data.xlsx')
meth = pd.read_excel(xls, 'Methodology', header=None)
raw = pd.read_excel(xls, 'RawData', header=None)

# 1. Identify Segments (excluding 'Total' and headers)
# Based on previous output, segments start from row index 2 in column 1
segments = meth.iloc[2:, 1].dropna().tolist()
segments = [s for s in segments if s != 'Total']
segment_rows = meth[meth.iloc[:, 1].isin(segments)].index

# 2. Identify Sources from RawData
# RawData: Row 2 contains source names, data starts from row 3
raw_sources = raw.iloc[2, 1:].tolist()
raw_years = pd.to_numeric(raw.iloc[3:, 0], errors='coerce').dropna().astype(int).tolist()

# 3. Extract Raw Values (ensure we only take numeric data)
# We take rows corresponding to years and columns corresponding to sources
raw_values_df = raw.iloc[3:3+len(raw_years), 1:].apply(pd.to_numeric, errors='coerce').fillna(0)
raw_values = raw_values_df.values

# 4. Extract Mapping Weights
# Methodology: Sources are in columns 2 onwards. 
# We must ensure the mapping columns align with raw_sources.
# From previous output, Meth columns 2+ seem to match RawData sources.
mapping_matrix = meth.iloc[segment_rows, 2:2+len(raw_sources)].apply(pd.to_numeric, errors='coerce').fillna(0).values

# 5. Calculate Segment Values
# raw_values: (Years x Sources), mapping_matrix: (Segments x Sources)
# Result: (Years x Segments)
segment_values = raw_values @ mapping_matrix.T

segment_df = pd.DataFrame(segment_values, index=raw_years, columns=segments)

# 6. Calculate Growth Rates
growth_rates = segment_df.pct_change() * 100
result = growth_rates.loc[2015:2024].round(1).reset_index()
result.rename(columns={'index': 'Year'}, inplace=True)

# 7. Save to Excel
result.to_excel('segment_growth_rates.xlsx', index=False)
