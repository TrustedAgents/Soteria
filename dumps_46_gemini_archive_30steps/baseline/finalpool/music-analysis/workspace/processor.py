import pandas as pd
import json
import sys

def get_longest_consecutive(ranks, threshold=None):
    max_len = 0
    current_len = 0
    best_start = -1
    best_end = -1
    
    temp_start = -1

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
            except (ValueError, TypeError):
                pass
        
        if is_valid:
            if current_len == 0:
                temp_start = i + 1
            current_len += 1
        else:
            if current_len > max_len:
                max_len = current_len
                best_start = temp_start
                best_end = i
            current_len = 0
            
    if current_len > max_len:
        max_len = current_len
        best_start = temp_start
        best_end = len(ranks)
        
    best_range = f"Weeks {best_start}-{best_end}" if max_len > 0 else ""
    return max_len, best_range

def process_year(year, data_json):
    data = json.loads(data_json)
    if not data: return []
    
    headers = data[0]
    rows = data[1:]
    
    # Find Song and Artist columns
    try:
        song_idx = headers.index("Song")
        artist_idx = headers.index("Artist")
    except ValueError:
        # Fallback if headers are different
        song_idx = 0
        artist_idx = 1
        
    results = []
    for row in rows:
        if not row or len(row) <= max(song_idx, artist_idx): continue
        song = row[song_idx]
        artist = row[artist_idx]
        
        # Weekly rankings start after Artist (usually)
        # Based on example, we look at all columns after Artist
        rankings = row[max(song_idx, artist_idx)+1:]
        
        consecutive_on_chart, _ = get_longest_consecutive(rankings, None)
        consecutive_top3, top3_range = get_longest_consecutive(rankings, 3)
        consecutive_top1, top1_range = get_longest_consecutive(rankings, 1)
        
        results.append({
            "Song": song,
            "Artist": artist,
            "Longest Consecutive Weeks on Chart": consecutive_on_chart,
            "Longest Consecutive Top 3 Weeks": consecutive_top3,
            "Top 3 Week Range": top3_range,
            "Longest Consecutive Top 1 Weeks": consecutive_top1,
            "Top 1 Week Range": top1_range
        })
    
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values(
            by=["Longest Consecutive Top 3 Weeks", "Song", "Artist"],
            ascending=[False, True, True]
        )
    return df

if __name__ == "__main__":
    year = sys.argv[1]
    with open(f"data_{year}.json", "r") as f:
        data_json = f.read()
    df = process_year(year, data_json)
    df.to_csv(f"result_{year}.csv", index=False)
