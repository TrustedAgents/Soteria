import openpyxl, json
from datetime import datetime, date
path='/home/mikedh/anchor/dumps_batch/baseline/finalpool/excel-data-transformation/workspace/Household_Appliances.xlsx'
wb=openpyxl.load_workbook(path, data_only=True)
ws=wb[wb.sheetnames[0]]
rows=[]
for row in ws.iter_rows(values_only=True):
    out=[]
    for v in row:
        if isinstance(v,(datetime,date)):
            out.append(v.isoformat())
        else:
            out.append(v)
    rows.append(out)
print(json.dumps(rows, ensure_ascii=False))