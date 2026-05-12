import pandas as pd
import json

def get_streak(rankings, threshold=None):
    max_streak = 0
    current_streak = 0
    best_range = ''
    temp_start = 0
    for i, rank in enumerate(rankings):
        try:
            if rank is None or str(rank).strip() == '' or str(rank).strip().lower() in ['nan', 'black']:
                val = None
            else:
                val = float(str(rank).strip())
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

def process_and_save(all_data):
    writer = pd.ExcelWriter('music_analysis_result.xlsx', engine='xlsxwriter')
    for year, data in all_data.items():
        if not data: continue
        df_raw = pd.DataFrame(data)
        headers = df_raw.iloc[0]
        df = df_raw.iloc[1:].copy()
        df.columns = headers
        results = []
        for _, row in df.iterrows():
            song = str(row.get('Song', '')).strip()
            artist = str(row.get('Artist', '')).strip()
            if not song or song.lower() == 'nan' or not artist or artist.lower() == 'nan': continue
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
            res_df = res_df.sort_values(by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'], ascending=[False, True, True])
        res_df.to_excel(writer, sheet_name=year, index=False)
    writer.close()
