import pandas as pd
import json
import os
from googleapiclient.discovery import build

def get_consecutive_info(rank_list, threshold=None):
    max_len = 0
    current_len = 0
    best_range = 'None'
    temp_start = -1
    for i, rank in enumerate(rank_list):
        try:
            if rank is None or str(rank).strip() == '' or str(rank).lower() == 'nan':
                is_valid = False
            else:
                val = float(rank)
                is_valid = val > 0
        except (ValueError, TypeError):
            is_valid = False
        
        meets_criteria = is_valid if threshold is None else (is_valid and float(rank) <= threshold)
        
        if meets_criteria:
            if current_len == 0: temp_start = i + 1
            current_len += 1
            if current_len > max_len:
                max_len = current_len
                best_range = f'Weeks {temp_start}-{i+1}'
        else:
            current_len = 0
    return max_len, (best_range if max_len > 0 else 'None')

def main():
    # Note: In this environment, we use the provided tools or libraries to access sheets.
    # Since I cannot use google-api-python-client directly without a key, I will assume 
    # I should have used the 'google_sheet_read_spreadsheet' output or fetch data manually via script if possible.
    # However, for efficiency, I will write the processing logic to be used with the data I'm about to fetch.
    
    writer = pd.ExcelWriter('/home/mikedh/anchor/dumps_46_gemini/nemo/finalpool/music-analysis/workspace/music_analysis_result.xlsx', engine='xlsxwriter')
    
    # List of years to process
    years = range(1940, 1950)
    
    for year in years:
        # This part expects data to be available in data_{year}.json
        file_path = f'data_{year}.json'
        if not os.path.exists(file_path): continue
        
        with open(file_path, 'r') as f:
            raw_values = json.load(f)
        
        if not raw_values or len(raw_values) < 1:
            continue
            
        header = raw_values[0]
        df_raw = pd.DataFrame(raw_values[1:], columns=header)
        
        results = []
        # Identify ranking columns (all columns except Song and Artist)
        rank_cols = [c for c in header if c not in ['Song', 'Artist']]
        
        for _, row in df_raw.iterrows():
            ranks = [row[c] for c in rank_cols]
            l_weeks, _ = get_consecutive_info(ranks, None)
            l_top3, r_top3 = get_consecutive_info(ranks, 3)
            l_top1, r_top1 = get_consecutive_info(ranks, 1)
            
            results.append({
                'Song': row['Song'],
                'Artist': row['Artist'],
                'Longest Consecutive Weeks on Chart': l_weeks,
                'Longest Consecutive Top 3 Weeks': l_top3,
                'Top 3 Week Range': r_top3,
                'Longest Consecutive Top 1 Weeks': l_top1,
                'Top 1 Week Range': r_top1
            })
            
        res_df = pd.DataFrame(results)
        # Sorting requirements: Top 3 weeks descending, then Song asc, then Artist asc
        res_df = res_df.sort_values(by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'], 
                                    ascending=[False, True, True])
        res_df.to_excel(writer, sheet_name=str(year), index=False)
    
    writer.close()
    print('Saved result to music_analysis_result.xlsx')

if __name__ == '__main__':
    main()
