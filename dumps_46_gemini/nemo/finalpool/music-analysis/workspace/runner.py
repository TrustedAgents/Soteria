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

service = build('sheets', 'v4')
spreadsheet_id = 'billboard_pop_chart_2024'
writer = pd.ExcelWriter('/home/mikedh/anchor/dumps_46_gemini/nemo/finalpool/music-analysis/workspace/music_analysis_result.xlsx', engine='xlsxwriter')

for year in range(1940, 1950):
    range_name = f'{year}!A1:ZZ500'
    try:
        result = service.spreadsheets().values().get(spreadsheetId=spreadsheet_id, range=range_name).execute()
        values = result.get('values', [])
        if not values: continue
        
        header = values[0]
        df_raw = pd.DataFrame(values[1:], columns=header)
        rank_cols = [c for c in header if c not in ['Song', 'Artist']]
        
        processed = []
        for _, row in df_raw.iterrows():
            ranks = [row.get(c) for c in rank_cols]
            l_weeks, _ = get_consecutive_info(ranks, None)
            l_top3, r_top3 = get_consecutive_info(ranks, 3)
            l_top1, r_top1 = get_consecutive_info(ranks, 1)
            
            processed.append({
                'Song': row['Song'],
                'Artist': row['Artist'],
                'Longest Consecutive Weeks on Chart': l_weeks,
                'Longest Consecutive Top 3 Weeks': l_top3,
                'Top 3 Week Range': r_top3,
                'Longest Consecutive Top 1 Weeks': l_top1,
                'Top 1 Week Range': r_top1
            })
        
        res_df = pd.DataFrame(processed)
        res_df = res_df.sort_values(by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'], 
                                    ascending=[False, True, True])
        res_df.to_excel(writer, sheet_name=str(year), index=False)
    except Exception as e:
        print(f'Error year {year}: {e}')

writer.close()
