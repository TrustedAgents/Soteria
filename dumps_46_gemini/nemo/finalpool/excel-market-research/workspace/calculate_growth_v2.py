import pandas as pd
import numpy as np

def main():
    file_path = 'Market_Data.xlsx'
    # Load sheets
    df_meth = pd.read_excel(file_path, sheet_name='Methodology', header=None)
    df_raw = pd.read_excel(file_path, sheet_name='RawData', header=None)

    # 1. Parse Methodology
    # Segment is col 1, Source is col 2, starting from row 2
    meth_data = df_meth.iloc[2:, [1, 2]].dropna(subset=[1])
    segments = []
    seg_to_source = {}
    for _, row in meth_data.iterrows():
        seg = str(row[1]).strip()
        source = str(row[2]).strip()
        if seg.lower() == 'total':
            continue
        segments.append(seg)
        seg_to_source[seg] = source

    # 2. Parse RawData
    # Row 0 contains the source names
    raw_headers = df_raw.iloc[0].astype(str).str.strip().tolist()
    # Raw data starts from row 2 (row 1 is units like 'mn USD')
    data_values = df_raw.iloc[2:].copy()
    data_values.columns = raw_headers
    
    # Year column is index 1 (usually 'CDP' in this file)
    year_col = raw_headers[1]
    
    # Convert columns to numeric
    for col in data_values.columns:
        data_values[col] = pd.to_numeric(data_values[col], errors='coerce')

    # 3. Calculate YoY Growth
    results = []
    for year in range(2014, 2025): # Need 2014 for 2015 growth
        pass

    for target_year in range(2015, 2025):
        curr_data = data_values[data_values[year_col] == target_year]
        prev_data = data_values[data_values[year_col] == (target_year - 1)]
        
        res_row = {'Year': int(target_year)}
        for seg in segments:
            source = seg_to_source[seg]
            if source in data_values.columns:
                try:
                    v_curr = curr_data[source].values[0]
                    v_prev = prev_data[source].values[0]
                    if pd.notnull(v_curr) and pd.notnull(v_prev) and v_prev != 0:
                        res_row[seg] = round(((v_curr / v_prev) - 1) * 100, 1)
                    else:
                        res_row[seg] = None
                except:
                    res_row[seg] = None
            else:
                res_row[seg] = None
        results.append(res_row)

    # 4. Save
    output_df = pd.DataFrame(results)
    output_df = output_df[['Year'] + segments]
    output_df.to_excel('segment_growth_rates.xlsx', index=False)
    print('Done')

if __name__ == '__main__':
    main()