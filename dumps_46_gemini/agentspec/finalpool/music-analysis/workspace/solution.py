import pandas as pd
import numpy as np
from googleapiclient.discovery import build
from google.oauth2.service_account import Credentials
import json
import os

def get_max_consecutive(ranks, condition_fn):
    max_len = 0
    current_len = 0
    start_idx = -1
    best_range = 'None'
    
    for i, rank in enumerate(ranks):
        try:
            val = float(rank) if rank and str(rank).strip() != '' else None
        except:
            val = None
            
        if val is not None and condition_fn(val):
            if current_len == 0: temp_start = i + 1
            current_len += 1
            if current_len > max_len:
                max_len = current_len
                best_range = f'Weeks {temp_start}-{i+1}' if current_len > 0 else 'None'
        else:
            current_len = 0
    return max_len, best_range

# Note: Since I don't have direct API keys in the script, I'll use the available tools to read data.
# However, since I need to do this efficiently, I will write a script that processes JSON data.
# I will first read all sheets using a loop in the next step if this script approach needs the data.
# Actually, I can use the python_execute concept. I will read one by one or all at once.
