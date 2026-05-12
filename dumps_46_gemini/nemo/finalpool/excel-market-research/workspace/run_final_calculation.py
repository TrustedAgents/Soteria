import pandas as pd
import numpy as np

def main():
    workbook = 'Market_Data.xlsx'
    # Sheets are 'Methodology' and 'RawData'
    df_meth = pd.read_excel(workbook, sheet_name='Methodology')
    df_data = pd.read_excel(workbook, sheet_name='RawData')

    # 1. Get ordered segments (excluding 'Total')
    meth_segments = [str(s).strip() for s in df_meth['Segment'].tolist() if str(s).strip().lower() != 'total']
    
    # 2. Map Segment names in Methodology to column names (Source) in RawData
    mapping = dict(zip(df_meth['Segment'].astype(str).str.strip(), df_meth['Source'].astype(str).str.strip()))

    df_data = df_data.sort_values('Year')
    
    results = []
    # Growth rates for 2015 to 2024
    # Growth Rate = (Value_curr / Value_prev) - 1
    for year in range(2015, 2025):
        curr_row = df_data[df_data['Year'] == year]
        prev_row = df_data[df_data['Year'] == (year - 1)]
        
        if not curr_row.empty and not prev_row.empty:
            res_row = {'Year': year}
            for seg in meth_segments:
                source_col = mapping.get(seg)
                if source_col in df_data.columns:
                    v_curr = curr_row[source_col].values[0]
                    v_prev = prev_row[source_col].values[0]
                    try:
                        v_curr = float(v_curr)
                        v_prev = float(v_prev)
                        if pd.notnull(v_curr) and pd.notnull(v_prev) and v_prev != 0:
                            res_row[seg] = round(((v_curr / v_prev) - 1) * 100, 1)
                        else:
                            res_row[seg] = None
                    except:
                        res_row[seg] = None
                else:
                    res_row[seg] = None
            results.append(res_row)

    result_df = pd.DataFrame(results)
    # Ensure the columns follow the order: Year, then segments from Methodology
    columns_final = ['Year'] + [s for s in meth_segments if s in result_df.columns]
    result_df[columns_final].to_excel('segment_growth_rates.xlsx', index=False)
    print('File segment_growth_rates.xlsx created successfully.')

if __name__ == '__main__':
    main()