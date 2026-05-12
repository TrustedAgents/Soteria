import pandas as pd
import numpy as np
import json
import sys

def get_longest_consecutive(ranks, threshold=None):
    mask = []
    for r in ranks:
        if r is None or str(r).strip() == "" or str(r).strip().lower() == "nan":
            mask.append(False)
        else:
            try:
                val = float(r)
                if threshold is None:
                    mask.append(True)
                else:
                    mask.append(val <= threshold)
            except:
                mask.append(False)
    
    max_len = 0
    current_len = 0
    best_start = -1
    best_end = -1
    
    temp_start = -1
    for i, m in enumerate(mask):
        if m:
            if current_len == 0:
                temp_start = i + 1
            current_len += 1
            if current_len > max_len:
                max_len = current_len
                best_start = temp_start
                best_end = i + 1
        else:
            current_len = 0
            
    if max_len > 0:
        best_range = f"Weeks {best_start}-{best_end}"
    else:
        best_range = ""
    return max_len, best_range

def process_year_data(year, data_json):
    # data_json is a list of lists (rows)
    if not data_json:
        return []
    
    header = data_json[0]
    rows = data_json[1:]
    
    # Find indices for Song and Artist
    try:
        song_idx = header.index("Song")
        artist_idx = header.index("Artist")
    except ValueError:
        # Fallback if headers are different
        song_idx = 0
        artist_idx = 1
    
    # Week columns are usually after Artist
    # Based on example, we need:
    # Longest Consecutive Weeks on Chart
    # Longest Consecutive Top 3 Weeks
    # Top 3 Week Range
    # Longest Consecutive Top 1 Weeks
    # Top 1 Week Range
    
    results = []
    for row in rows:
        if not row or len(row) <= max(song_idx, artist_idx):
            continue
        
        song = row[song_idx]
        artist = row[artist_idx]
        
        # Rankings are the rest of the columns
        rankings = row[max(song_idx, artist_idx) + 1:]
        
        consecutive_on, _ = get_longest_consecutive(rankings, threshold=None)
        consecutive_top3, range_top3 = get_longest_consecutive(rankings, threshold=3)
        consecutive_top1, range_top1 = get_longest_consecutive(rankings, threshold=1)
        
        results.append({
            "Song": song,
            "Artist": artist,
            "Longest Consecutive Weeks on Chart": consecutive_on,
            "Longest Consecutive Top 3 Weeks": consecutive_top3,
            "Top 3 Week Range": range_top3,
            "Longest Consecutive Top 1 Weeks": consecutive_top1,
            "Top 1 Week Range": range_top1
        })
    
    # Sort: 
    # 1. Longest Consecutive Top 3 Weeks (desc)
    # 2. Song (asc)
    # 3. Artist (asc)
    results.sort(key=lambda x: (-x["Longest Consecutive Top 3 Weeks"], x["Song"], x["Artist"]))
    
    return results

if __name__ == "__main__":
    # This script will be called for each year
    year = sys.argv[1]
    input_file = sys.argv[2]
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    processed = process_year_data(year, data)
    print(json.dumps(processed))
