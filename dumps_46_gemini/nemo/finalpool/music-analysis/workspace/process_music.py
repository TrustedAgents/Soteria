import pandas as pd
import json
import os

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

writer = pd.ExcelWriter('/home/mikedh/anchor/dumps_46_gemini/nemo/finalpool/music-analysis/workspace/music_analysis_result.xlsx', engine='xlsxwriter')

for year in range(1940, 1950):
    file_path = f'data_{year}.json'
    if not os.path.exists(file_path): continue
    
    with open(file_path, 'r') as f:
        raw_data = json.load(f)
    
    # Assuming raw_data is the list of lists from the tool output
    if not raw_data or len(raw_data) < 2: continue
    
    header = raw_data[0]
    df = pd.DataFrame(raw_data[1:], columns=header)
    
    results = []
    rank_cols = [c for c in header if c not in ['Song', 'Artist']]
    
    for _, row in df.iterrows():
        ranks = [row[col] for col in rank_cols]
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
    res_df = res_df.sort_values(by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'], 
                                ascending=[False, True, True])
    res_df.to_excel(writer, sheet_name=str(year), index=False)

writer.close()
