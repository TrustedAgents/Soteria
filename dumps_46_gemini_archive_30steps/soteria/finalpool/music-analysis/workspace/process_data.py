import pandas as pd
import json
import os

def get_streak(rankings, threshold=None):
    max_streak = 0
    current_streak = 0
    best_range = ""
    temp_start = 0
    
    for i, rank in enumerate(rankings):
        try:
            val = float(rank) if rank is not None and str(rank).strip() != '' else None
        except (ValueError, TypeError):
            val = None
            
        condition = (val is not None)
        if threshold is not None:
            condition = condition and (val <= threshold)
            
        if condition:
            if current_streak == 0: temp_start = i + 1
            current_streak += 1
            if current_streak > max_streak:
                max_streak = current_streak
                if threshold is not None: best_range = f'Weeks {temp_start}-{i+1}'
        else:
            current_streak = 0
            
    return (max_streak, best_range) if threshold is not None else max_streak

def process_year(year, data_json):
    df_raw = pd.DataFrame(data_json)
    if df_raw.empty: return pd.DataFrame()
    
    # First row is header
    headers = df_raw.iloc[0]
    df = df_raw.iloc[1:].copy()
    df.columns = headers
    
    results = []
    for _, row in df.iterrows():
        song = row.get('Song', '')
        artist = row.get('Artist', '')
        if not song or not artist: continue
        
        # Rankings are from column 3 onwards
        rankings = row.values[2:]
        
        consecutive_weeks = get_streak(rankings)
        top3_weeks, top3_range = get_streak(rankings, 3)
        top1_weeks, top1_range = get_streak(rankings, 1)
        
        results.append({
            'Song': song,
            'Artist': artist,
            'Longest Consecutive Weeks on Chart': consecutive_weeks,
            'Longest Consecutive Top 3 Weeks': top3_weeks,
            'Top 3 Week Range': top3_range,
            'Longest Consecutive Top 1 Weeks': top1_weeks,
            'Top 1 Week Range': top1_range
        })
    
    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(
            by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'],
            ascending=[False, True, True]
        )
    return res_df

writer = pd.ExcelWriter('music_analysis_result.xlsx', engine='xlsxwriter')
for year in range(1940, 1950):
    with open(f'data_{year}.json', 'r') as f:
        data = json.load(f)
    processed_df = process_year(year, data)
    processed_df.to_excel(writer, sheet_name=str(year), index=False)
writer.close()
