import pandas as pd
import numpy as np
from googleapiclient.discovery import build
from google.oauth2 import service_account
import json
import os

def get_longest_streak(rankings, threshold=None):
    max_streak = 0
    current_streak = 0
    start_idx = -1
    best_range = ""
    
    for i, rank in enumerate(rankings):
        try:
            val = float(rank) if rank and str(rank).strip() != "" else None
        except ValueError:
            val = None
            
        condition = (val is not None)
        if threshold is not None:
            condition = condition and (val <= threshold)
            
        if condition:
            if current_streak == 0:
                temp_start = i + 1
            current_streak += 1
            if current_streak > max_streak:
                max_streak = current_streak
                if threshold is not None:
                    best_range = f"Weeks {temp_start}-{i+1}"
        else:
            current_streak = 0
            
    if threshold is not None and max_streak == 0:
        return 0, ""
    return max_streak if threshold is None else (max_streak, best_range)

spreadsheet_id = 'billboard_pop_chart_2024'
# Note: In a real environment, we'd use the tool to read, but for efficiency in one script 
# we will simulate the logic or assume the data is passed. 
# Since I can't run arbitrary python with google auth easily without the tool,
# I will write a script that processes JSON data I'll fetch.
