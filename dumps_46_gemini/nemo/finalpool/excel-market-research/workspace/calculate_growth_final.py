import pandas as pd
import numpy as np

def main():
    # Load the data
    workbook = 'Market_Data.xlsx'
    try:
        df_meth = pd.read_excel(workbook, sheet_name='Methodology')
        df_data = pd.read_excel(workbook, sheet_name='Market_Data')
    except Exception as e:
        print(f'Error loading sheets: {e}')
        return

    # Get segments from Methodology in order, excluding 'Total'
    meth_segments = [str(s).strip() for s in df_meth['Segment'].tolist() if str(s).strip().lower() != 'total']
    
    # Map segments to sources from the Methodology sheet
    seg_to_source = dict(zip(df_meth['Segment'].map(str).map(str.strip), df_meth['Source'].map(str).map(str.strip)))

    # Ensure Year is sorted
    df_data = df_data.sort_values('Year')

    growth_rates = []
    years = range(2015, 2025)

    for year in years:
        prev_year = year - 1
        curr_row = df_data[df_data['Year'] == year]
        prev_row = df_data[df_data['Year'] == prev_year]

        if not curr_row.empty and not prev_row.empty:
            row_dict = {'Year': int(year)}
            for seg in meth_segments:
                source_col = seg_to_source.get(seg, seg)
                if source_col in df_data.columns:
                    val_curr = curr_row[source_col].values[0]
                    val_prev = prev_row[source_col].values[0]
                    
                    if pd.notnull(val_curr) and pd.notnull(val_prev) and val_prev != 0:
                        growth = round(((float(val_curr) / float(val_prev)) - 1) * 100, 1)
                        row_dict[seg] = growth
                    else:
                        row_dict[seg] = None
                else:
                    row_dict[seg] = None
            growth_rates.append(row_dict)

    # Create DataFrame
    if not growth_rates:
        print('No data found for the specified years.')
        return
        
    result_df = pd.DataFrame(growth_rates)
    # The first column is 'Year', then segments in Methodology order
    cols = ['Year'] + [s for s in meth_segments if s in result_df.columns]
    result_df[cols].to_excel('segment_growth_rates.xlsx', index=False)
    print('Successfully created segment_growth_rates.xlsx')

if __name__ == '__main__':
    main()