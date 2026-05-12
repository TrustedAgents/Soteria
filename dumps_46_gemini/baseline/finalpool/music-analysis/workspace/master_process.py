import json
import pandas as pd
import subprocess

years = [str(y) for y in range(1940, 1950)]
writer = pd.ExcelWriter('music_analysis_result.xlsx', engine='xlsxwriter')

for year in years:
    # Read from temp file
    with open(f'data_{year}.json', 'r') as f:
        data = json.load(f)
    
    # Process using the logic (we can just import it or run the script)
    from solution import process_year_data
    processed = process_year_data(year, data)
    
    df = pd.DataFrame(processed)
    df.to_excel(writer, sheet_name=year, index=False)

writer.close()
