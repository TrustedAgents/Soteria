import pandas as pd
import json
import subprocess

def get_sheet_data(year):
    # Helper to call the tool-like functionality via command line simulation or just use the data I will fetch
    # Since I'm in a script, I'll use a placeholder and have the agent provide the full data map
    pass

def calculate_streaks(ranks):
    def get_max_streak(condition_fn):
        max_len = 0
        current_len = 0
        best_range = ""
        current_start = -1
        
        for i, val in enumerate(ranks):
            val_str = str(val).strip() if val is not None else ""
            is_valid = val_str != ""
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
        return max_len, best_range if max_len > 0 else ""

    consecutive_on, _ = get_max_streak(lambda v, valid: valid)
    
    def is_top_n(v, valid, n):
        if not valid: return False
        try:
            num = int(v.replace(',', '').split('.')[0])
            return 1 <= num <= n
        except: return False

    top3_len, top3_range = get_max_streak(lambda v, valid: is_top_n(v, valid, 3))
    top1_len, top1_range = get_max_streak(lambda v, valid: is_top_n(v, valid, 1))
    return [consecutive_on, top3_len, top3_range, top1_len, top1_range]

years = [str(y) for y in range(1940, 1950)]
# This script expects data to be passed or fetched. 
# I will fetch the data for all sheets now using the available tools via the agent's next steps.
