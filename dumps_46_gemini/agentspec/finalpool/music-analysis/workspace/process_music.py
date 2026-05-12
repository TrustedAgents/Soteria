import pandas as pd
import numpy as np
import json
import sys

def get_consecutive_stats(ranks, condition_fn):
    max_len = 0
    current_len = 0
    best_range = 'None'
    temp_start = -1
    
    for i, rank in enumerate(ranks):
        val = None
        try:
            if rank is not None and str(rank).strip() != '':
                val = float(rank)
        except:
            pass
            
        if val is not None and condition_fn(val):
            if current_len == 0: temp_start = i + 1
            current_len += 1
            if current_len > max_len:
                max_len = current_len
                best_range = f'Weeks {temp_start}-{i+1}'
        else:
            current_len = 0
    return max_len, best_range

def process_year_data(year, data):
    if not data or len(data) < 2:
        return pd.DataFrame()
    
    headers = data[0]
    rows = data[1:]
    df_raw = pd.DataFrame(rows, columns=headers[:len(rows[0])])
    
    results = []
    for _, row in df_raw.iterrows():
        song = row.get('Song', 'Unknown')
        artist = row.get('Artist', 'Unknown')
        # Weekly ranks start after Song and Artist
        ranks = row.values[2:]
        
        on_chart_len, _ = get_consecutive_stats(ranks, lambda x: True)
        top3_len, top3_range = get_consecutive_stats(ranks, lambda x: x <= 3)
        top1_len, top1_range = get_consecutive_stats(ranks, lambda x: x <= 1)
        
        results.append({
            'Song': song,
            'Artist': artist,
            'Longest Consecutive Weeks on Chart': on_chart_len,
            'Longest Consecutive Top 3 Weeks': top3_len,
            'Top 3 Week Range': top3_range,
            'Longest Consecutive Top 1 Weeks': top1_len,
            'Top 1 Week Range': top1_range
        })
    
    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values(
            by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'],
            ascending=[False, True, True]
        )
    return res_df

# Main execution wrapper will be triggered via shell after data collection
