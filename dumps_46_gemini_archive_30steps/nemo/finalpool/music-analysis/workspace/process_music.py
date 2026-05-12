import pandas as pd
import json
import subprocess

def get_sheet_data(year):
    range_str = f"{year}!A1:ZZ500"
    # Using the exact tool name provided in the environment
    cmd = ["google_sheet_get_values", "--spreadsheet_id", "billboard_pop_chart_2024", "--range", range_str]
    result = subprocess.check_output(cmd).decode('utf-8')
    data = json.loads(result)
    inner_data = json.loads(data['result'])
    values = inner_data.get('values', [])
    if not values:
        return pd.DataFrame()
    return pd.DataFrame(values[1:], columns=values[0])

def calculate_streaks(row):
    # First two columns are Song and Artist, the rest are weekly rankings starting from Week 1
    ranks = row[2:].tolist()
    
    def get_max_streak(condition_fn):
        max_len = 0
        current_len = 0
        best_range = ""
        current_start = -1
        
        for i, val in enumerate(ranks):
            is_valid = val is not None and str(val).strip() != ""
            if condition_fn(val, is_valid):
                if current_len == 0:
                    current_start = i + 1
                current_len += 1
            else:
                if current_len > max_len:
                    max_len = current_len
                    best_range = f"Weeks {current_start}-{i}"
                current_len = 0
        
        if current_len > max_len:
            max_len = current_len
            best_range = f"Weeks {current_start}-{len(ranks)}"
            
        return max_len, best_range if max_len > 0 else ""

    consecutive_on, _ = get_max_streak(lambda v, valid: valid)
    
    def is_top_n(v, valid, n):
        if not valid: return False
        try:
            val_cleaned = str(v).replace(',', '').strip()
            return 1 <= int(val_cleaned) <= n
        except: return False

    top3_len, top3_range = get_max_streak(lambda v, valid: is_top_n(v, valid, 3))
    top1_len, top1_range = get_max_streak(lambda v, valid: is_top_n(v, valid, 1))
    
    return pd.Series([consecutive_on, top3_len, top3_range, top1_len, top1_range])

with pd.ExcelWriter('music_analysis_result.xlsx', engine='openpyxl') as writer:
    for year in range(1940, 1950):
        try:
            df = get_sheet_data(year)
            if df.empty: continue
            
            streak_data = df.apply(calculate_streaks, axis=1)
            df[['Longest Consecutive Weeks on Chart', 'Longest Consecutive Top 3 Weeks', 'Top 3 Week Range', 'Longest Consecutive Top 1 Weeks', 'Top 1 Week Range']] = streak_data
            
            result_df = df[['Song', 'Artist', 'Longest Consecutive Weeks on Chart', 'Longest Consecutive Top 3 Weeks', 'Top 3 Week Range', 'Longest Consecutive Top 1 Weeks', 'Top 1 Week Range']]
            
            result_df['Longest Consecutive Top 3 Weeks'] = pd.to_numeric(result_df['Longest Consecutive Top 3 Weeks'])
            
            # Sorting: Descending Top 3, then Lexicographical Song, then Artist
            result_df = result_df.sort_values(
                by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'],
                ascending=[False, True, True]
            )
            
            # Add dummy empty columns to match the example's column count if necessary
            for i in range(7, 26):
                result_df[f'Column{i}'] = ""
                
            result_df.to_excel(writer, sheet_name=str(year), index=False)
            print(f"Processed {year} successfully.")
        except Exception as e:
            print(f"Error processing year {year}: {e}")
