import pandas as pd
import json
import subprocess

def get_consecutive_info(rank_list, threshold=None):
    max_len = 0
    current_len = 0
    best_range = 'None'
    temp_start = -1
    
    for i, rank in enumerate(rank_list):
        try:
            val = float(rank)
            is_valid = not pd.isna(val)
        except (ValueError, TypeError):
            val = None
            is_valid = False
            
        meets_criteria = False
        if threshold is None:
            meets_criteria = is_valid
        else:
            meets_criteria = is_valid and val <= threshold
            
        if meets_criteria:
            if current_len == 0: temp_start = i + 1
            current_len += 1
            if current_len > max_len:
                max_len = current_len
                best_range = f'Weeks {temp_start}-{i+1}'
        else:
            current_len = 0
    if max_len == 0: best_range = 'None'
    return max_len, best_range

# Note: This script assumes data will be passed or fetched via CLI tools if auth allows
# For this environment, I will use a loop to generate commands to fetch data for 1940-1949
