import pandas as pd
import numpy as np
import gspread
from google.oauth2.service_account import Credentials

def get_longest_consecutive(ranks, threshold=None):
    # ranks is a list of values (strings or numbers)
    # threshold: if None, any non-empty/non-black value counts.
    # if threshold is 3, only values <= 3 count.
    # if threshold is 1, only values == 1 count.
    
    max_len = 0
    current_len = 0
    best_range = ""
    current_start = -1
    
    best_start = -1
    best_end = -1

    for i, val in enumerate(ranks):
        is_valid = False
        if val is not None and str(val).strip() != "":
            try:
                rank_val = int(float(str(val).strip()))
                if threshold is None:
                    is_valid = True
                elif threshold == 3:
                    is_valid = (rank_val <= 3)
                elif threshold == 1:
                    is_valid = (rank_val == 1)
            except ValueError:
                pass
        
        if is_valid:
            if current_len == 0:
                current_start = i + 1
            current_len += 1
        else:
            if current_len > max_len:
                max_len = current_len
                best_start = current_start
                best_end = i
            current_len = 0
            
    if current_len > max_len:
        max_len = current_len
        best_start = current_start
        best_end = len(ranks)
        
    if max_len > 0:
        best_range = f"Weeks {best_start}-{best_end}"
    else:
        best_range = ""
        
    return max_len, best_range

# Since I cannot use gspread directly with the provided tools easily for all sheets, 
# I will use the google_sheet_read_spreadsheet tool in a loop or similar.
# Wait, I can't loop tool calls in python_execute. 
# I'll have to read each sheet one by one using the tool and then process.
# Actually, I can use the tool to read and then save to csv, then process.
