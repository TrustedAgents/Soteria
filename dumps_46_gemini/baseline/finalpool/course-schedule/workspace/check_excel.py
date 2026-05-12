import pandas as pd
import json

try:
    df = pd.read_excel('exam.xlsx')
    print("Columns:", df.columns.tolist())
    print("All courses in Excel:", df['课程名称'].unique().tolist())
    print(df.to_json(orient='records', force_ascii=False))
except Exception as e:
    print(f"Error: {e}")
