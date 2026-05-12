import pandas as pd
import json
import os
from googleapiclient.discovery import build
from google.oauth2.service_account import Credentials

# Note: In this environment, I cannot directly call google_sheet_get_values from inside python_execute efficiently without credentials.
# Instead, I will use a script that processes JSON data which I will feed it after fetching via the tool.

def calculate_streaks(ranks):
    def get_max_streak(condition_fn):
        max_len = 0
        current_len = 0
        best_range = ''
        current_start = -1
        for i, val in enumerate(ranks):
            val_str = str(val).strip() if val is not None else ''
            is_valid = val_str != ''
            if condition_fn(val_str, is_valid):
                if current_len == 0: current_start = i + 1
                current_len += 1
            else:
                if current_len > max_len:
                    max_len = current_len
                    best_range = f'Weeks {current_start}-{i}'
                current_len = 0
        if current_len > max_len:
            max_len = current_len
            best_range = f'Weeks {current_start}-{len(ranks)}'
        return max_len, best_range if max_len > 0 else ''

    consecutive_on, _ = get_max_streak(lambda v, valid: valid)
    def is_top_n(v, valid, n):
        if not valid: return False
        try:
            num = int(float(v.replace(',', '')))
            return 1 <= num <= n
        except: return False

    top3_len, top3_range = get_max_streak(lambda v, valid: is_top_n(v, valid, 3))
    top1_len, top1_range = get_max_streak(lambda v, valid: is_top_n(v, valid, 1))
    return [consecutive_on, top3_len, top3_range, top1_len, top1_range]

def process_data():
    with open('data.json', 'r') as f:
        all_data = json.load(f)
    
    with pd.ExcelWriter('music_analysis_result.xlsx', engine='openpyxl') as writer:
        for year in range(1940, 1950):
            year_str = str(year)
            if year_str not in all_data: continue
            values = all_data[year_str]
            if not values: continue
            
            df_rows = []
            for row in values[1:]:
                if len(row) < 2: continue
                song, artist = row[0], row[1]
                ranks = row[2:]
                results = calculate_streaks(ranks)
                df_rows.append([song, artist] + results)
            
            df = pd.DataFrame(df_rows, columns=['Song', 'Artist', 'Longest Consecutive Weeks on Chart', 'Longest Consecutive Top 3 Weeks', 'Top 3 Week Range', 'Longest Consecutive Top 1 Weeks', 'Top 1 Week Range'])
            df = df.sort_values(by=['Longest Consecutive Top 3 Weeks', 'Song', 'Artist'], ascending=[False, True, True])
            df.to_excel(writer, sheet_name=year_str, index=False)

if __name__ == '__main__':
    process_data()
