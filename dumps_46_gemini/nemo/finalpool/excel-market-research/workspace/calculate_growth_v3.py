import pandas as pd
import numpy as np

def main():
    file_path = 'Market_Data.xlsx'
    # Load sheets without headers to handle merged/offset headers manually
    df_meth = pd.read_excel(file_path, sheet_name='Methodology', header=None)
    df_raw = pd.read_excel(file_path, sheet_name='RawData', header=None)

    # 1. Parse Methodology
    # Segment is in column index 1, Source is in column index 2
    # Based on peeks, data starts from row 2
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
    # Row 2 onwards contains numeric data
    data_values = df_raw.iloc[2:].copy()
    data_values.columns = raw_headers
    
    # Column index 1 index is the Year column (labeled 'CDP' in the file)
    year_col = raw_headers[1]
    
    # Convert columns to numeric for calculation
    for col in data_values.columns:
        data_values[col] = pd.to_numeric(data_values[col], errors='coerce')

    # 3. Calculate YoY Growth from 2015 to 2024
    results = []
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
                        # Growth Rate % = ((New / Old) - 1) * 100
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
    # Ensure columns follow 'Year' and then segments in Methodology order
    output_df = output_df[['Year'] + segments]
    output_df.to_excel('segment_growth_rates.xlsx', index=False)
    print('Successfully generated segment_growth_rates.xlsx')

if __name__ == '__main__':
    main()