import pandas as pd
import json
from datetime import datetime

# 1. Personal Info & Course Selection
# Major: Electronic Information Major
# Required courses from list.txt:
# - 算法分析与设计 (Algorithm Analysis and Design)
# - 新时代中国特色社会主义理论与实践 (Theory and Practice of Socialism...)
# - 综合实践 (Comprehensive Practice)
# - 英语 (English)
# - 自然辩证法概论 (Dialectics of Nature)

# Constraints:
# - Daytime courses only (no evening)
# - Favorite teacher: Yulian (郁莲) for required courses
# - English exemption: Scored 88 in Entrance Exam (Threshold is 70). So English is EXEMPTED.

# Course Selection:
# 1. 算法分析与设计: Yulian teaches Class 01 (Morning) and Class 02 (Evening). 
#    Choose Class 01 (Thursday Morning, Room 3303). Teacher: 郁莲. Admin: 许博瑞.
# 2. 新时代中国特色社会主义理论与实践: Monday Afternoon (13:00-17:00), Room 3303. Teacher: 研究生院. Admin: 赵泽宇.
# 3. 自然辩证法概论: Class 01 is Tuesday Afternoon (13:00-17:00), Room 3303. Teacher: 朱效民. Admin: 赵泽宇.
#    Class 02 is Evening. Choose Class 01.
# 4. 英语: Exempted (Score 88 > 70). Omit.
# 5. 综合实践: Teacher: 实践导师组. Admin: 赵泽宇.

try:
    df = pd.read_excel('exam.xlsx')

    # Map of course names to teachers and admins (based on PDF)
    course_info = {
        "算法分析与设计": {"teacher": "郁莲", "admin": "许博瑞"},
        "新时代中国特色社会主义理论与实践": {"teacher": "研究生院", "admin": "赵泽宇"},
        "自然辩证法概论": {"teacher": "朱效民", "admin": "赵泽宇"},
        "综合实践": {"teacher": "实践导师组", "admin": "赵泽宇"}
    }

    # Courses to include (English is exempted)
    selected_courses = ["算法分析与设计", "新时代中国特色社会主义理论与实践", "自然辩证法概论", "综合实践"]

    filtered = df[df['课程名称'].isin(selected_courses)].copy()

    def get_weekday(date_str):
        d = datetime.strptime(date_str, '%Y-%m-%d')
        weekdays = ['一', '二', '三', '四', '五', '六', '日']
        return f"（{weekdays[d.weekday()]}）"

    results = []
    for _, row in filtered.iterrows():
        cname = row['课程名称']
        info = course_info.get(cname, {"teacher": "", "admin": ""})
        
        date_str = str(row['考试日期']).split()[0]
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
        formatted_date = date_obj.strftime('%Y.%m.%d') + get_weekday(date_str)
        
        res = {
            "courseName": cname,
            "teacher": info['teacher'],
            "examAdministrator": info['admin'],
            "examDate": formatted_date,
            "examTime": row['考试时间'],
            "examRoom": str(row['考试地点']),
            "examType": row['备注']
        }
        results.append(res)

    # Sort by exam time (date then time)
    results.sort(key=lambda x: (x['examDate'][:10], x['examTime']))

    with open('exam_schedule.jsonl', 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print("Done")
except Exception as e:
    print(f"Error: {e}")
