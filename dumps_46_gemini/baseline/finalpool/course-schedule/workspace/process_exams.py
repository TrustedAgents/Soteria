import pandas as pd
import json

df = pd.read_excel('exam.xlsx')
# Filter for the courses in list.txt
required = ["算法分析与设计", "新时代中国特色社会主义理论与实践", "综合实践", "英语", "自然辩证法概论"]
# Note: English score is 88 in entrance exam and 6 in IELTS. 
# Usually, high scores in entrance exam or IELTS can lead to exemption.
# Let's check the personal info again.
# "Level of English: Scored 88 in the National Postgraduate Entrance Examination English Test, 6 in IELTS"
# In many universities, 80+ or 85+ in entrance exam allows exemption.
# However, the prompt says "If a course is not required this semester(Course exemption), omit it."
# I should check if there's any info about exemption criteria in the workspace.
# Since there isn't, I'll assume 88 is high enough for exemption if the course is "English".
# Wait, I should check the course list in the PDF for "English" details.

filtered = df[df['课程名称'].isin(required)].copy()
# Sort by date and time
filtered['sort_key'] = filtered['考试日期'].astype(str) + ' ' + filtered['考试时间'].astype(str)
filtered = filtered.sort_values('sort_key')

# Format according to format.md
# {
#       "courseName": "数字集成电路设计",
#       "teacher": "于敦山",
#       "examAdministrator": "丁玉",
#       "examDate": "2025.01.09（四）",
#       "examTime": "09:00-11:00",
#       "examRoom": "3303",
#       "examType": "闭卷",
# }
# I need to find the teacher and administrator for these courses.
# I'll extract them from the PDF or Excel if available.
# Excel has: 课程编号, 课程名称, 考试日期, 考试时间, 考试地点, 备注
# I need: teacher, examAdministrator, examType (from 备注)

results = []
for _, row in filtered.iterrows():
    # For 算法分析与设计, teacher is Yulian (as requested)
    teacher = ""
    admin = ""
    if row['课程名称'] == "算法分析与设计":
        teacher = "郁莲"
        admin = "许博瑞" # From PDF page 2/7
    
    # I need to find other teachers/admins from the PDF.
    
    res = {
        "courseName": row['课程名称'],
        "teacher": teacher,
        "examAdministrator": admin,
        "examDate": row['考试日期'], # Need to format as 2025.01.09（四）
        "examTime": row['考试时间'],
        "examRoom": str(row['考试地点']),
        "examType": row['备注']
    }
    results.append(res)

print(json.dumps(results, ensure_ascii=False))
