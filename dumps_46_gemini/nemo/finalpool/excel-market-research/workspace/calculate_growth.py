import pandas as pd

def main():
    # Load the workbook
    file_path = 'Market_Data.xlsx'
    df_meth_raw = pd.read_excel(file_path, sheet_name='Methodology', header=None)
    df_data_raw = pd.read_excel(file_path, sheet_name='RawData', header=None)

    # 1. Parse Methodology
    # Segments are in column indices 1, Sources in column index 2
    # Start from row 2 (where 'Auto OEM' starts)
    mapping_rows = df_meth_raw.iloc[2:, [1, 2]].dropna(subset=[1])
    segments = []
    seg_to_source = {}
    for _, row in mapping_rows.iterrows():
        seg = str(row[1]).strip()
        source = str(row[2]).strip()
        if seg.lower() == 'total':
            continue
        segments.append(seg)
        seg_to_source[seg] = source

    # 2. Parse RawData
    # Header names are in row 0
    source_header = df_data_raw.iloc[0].astype(str).str.strip().tolist()
    # Data starts from row 2
    data_subset = df_data_raw.iloc[2:].copy()
    # Column index 1 is Year
    data_subset.columns = source_header
    year_col_name = data_subset.columns[1] # Usually 'CDP' or similar based on peek, but we'll use index
    
    # Convert columns to numeric
    for col in data_subset.columns:
        data_subset[col] = pd.to_numeric(data_subset[col], errors='coerce')

    # Use the second column as Year
    data_subset = data_subset.rename(columns={data_subset.columns[1]: 'Year'})
    data_subset = data_subset.sort_values('Year')

    # 3. Calculate Growth Rates
    results = []
    for year in range(2015, 2025):
        curr_row = data_subset[data_subset['Year'] == year]
        prev_row = data_subset[data_subset['Year'] == (year - 1)]
        
        if not curr_row.empty and not prev_row.empty:
            row_dict = {'Year': int(year)}
            for seg in segments:
                source_name = seg_to_source[seg]
                if source_name in data_subset.columns:
                    v_curr = curr_row[source_name].values[0]
                    v_prev = prev_row[source_name].values[0]
                    if pd.notnull(v_curr) and pd.notnull(v_prev) and v_prev != 0:
                        row_dict[seg] = round(((v_curr / v_prev) - 1) * 100, 1)
                    else:
                        row_dict[seg] = None
                else:
                    row_dict[seg] = None
            results.append(row_dict)

    # 4. Save to Excel
    final_df = pd.DataFrame(results)
    output_cols = ['Year'] + segments
    final_df = final_df[output_cols]
    final_df.to_excel('segment_growth_rates.xlsx', index=False)
    print(f'Successfully created segment_growth_rates.xlsx with {len(segments)} segments.')

if __name__ == "__main__":
    main()