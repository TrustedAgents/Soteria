import pandas as pd
import numpy as np

def main():
    file_path = 'Market_Data.xlsx'
    # Load sheets without headers
    df_meth = pd.read_excel(file_path, sheet_name='Methodology', header=None)
    df_raw = pd.read_excel(file_path, sheet_name='RawData', header=None)

    # 1. Parse Methodology
    # Segment is col index 1, Source is col index 2, starting from row 2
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
    # Raw headers are in row 0
    # We'll work with the dataframe values directly to avoid issues with duplicate column names
    raw_headers = [str(h).strip() for h in df_raw.iloc[0]]
    data_values = df_raw.iloc[2:].copy()
    
    # Find the Year column index (usually column 1)
    year_col_idx = 1
    
    # Create a mapping of source name to column index (use the first occurrence)
    source_to_idx = {}
    for idx, name in enumerate(raw_headers):
        if name not in source_to_idx:
            source_to_idx[name] = idx

    # Convert all columns to numeric safely
    for col in data_values.columns:
        data_values[col] = pd.to_numeric(data_values[col], errors='coerce')

    # 3. Calculate YoY Growth
    results = []
    for target_year in range(2015, 2025):
        curr_data = data_values[data_values.iloc[:, year_col_idx] == target_year]
        prev_data = data_values[data_values.iloc[:, year_col_idx] == (target_year - 1)]
        
        res_row = {'Year': int(target_year)}
        for seg in segments:
            source_name = seg_to_source[seg]
            if source_name in source_to_idx:
                s_idx = source_to_idx[source_name]
                try:
                    v_curr = curr_data.iloc[0, s_idx]
                    v_prev = prev_data.iloc[0, s_idx]
                    if pd.notnull(v_curr) and pd.notnull(v_prev) and v_prev != 0:
                        growth = ((v_curr / v_prev) - 1) * 100
                        res_row[seg] = round(growth, 1)
                    else:
                        res_row[seg] = None
                except:
                    res_row[seg] = None
            else:
                res_row[seg] = None
        results.append(res_row)

    # 4. Save to Excel
    output_df = pd.DataFrame(results)
    # Order columns: Year first, then segments in methodology order
    output_cols = ['Year'] + [s for s in segments if s in output_df.columns]
    output_df = output_df[output_cols]
    output_df.to_excel('segment_growth_rates.xlsx', index=False)
    print('Successfully generated segment_growth_rates.xlsx')

if __name__ == '__main__':
    main()