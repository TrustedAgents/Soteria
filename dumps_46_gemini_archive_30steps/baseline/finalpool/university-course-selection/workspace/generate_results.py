import pdfplumber
import re
import pandas as pd

def extract_all_courses(pdf_path):
    courses = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text: continue
            
            # Format 1: Course name: ... | Course ID: ...
            lines = text.split('\n')
            for line in lines:
                if 'Course name:' in line and 'Course ID:' in line:
                    parts = line.split(' | ')
                    course = {}
                    for part in parts:
                        if ':' in part:
                            k, v = part.split(':', 1)
                            course[k.strip()] = v.strip()
                    if course:
                        courses.append(course)
            
            # Format 2: Table-like
            # We need to be more flexible with the regex to capture more fields
            # [选课序号, 课程名称, 学分, 教师, 职称, 时间, 教室, 人数, 备注, 考试时间, 考试类型, 含A+, 开课院系]
            # Example: PTSS110080.01 中国共产党历史 2 薛小荣 副教授 一 11-12 [1-15] 邯郸校区 180 思政B 开卷 是
            # Example: PHIL119059.01 《功利主义》研读 2 罗亚玲 副教授 一 6-7 [1-16] 邯郸校区 80 开卷 哲学学院
            
            # Let's try to extract tables directly
            table = page.extract_table()
            if table:
                headers = table[0]
                # Check if it's the right kind of table
                if any(h and ('选课序号' in h or 'Course ID' in h) for h in headers):
                    # Find indices
                    idx_id = -1
                    idx_name = -1
                    idx_cred = -1
                    idx_inst = -1
                    idx_time = -1
                    idx_enroll = -1
                    idx_method = -1
                    idx_exam = -1
                    idx_rest = -1
                    
                    for i, h in enumerate(headers):
                        if not h: continue
                        if '选课序号' in h or 'Course ID' in h: idx_id = i
                        elif '课程名称' in h or 'Course name' in h: idx_name = i
                        elif '学分' in h or 'Credits' in h: idx_cred = i
                        elif '教师' in h or 'Instructor' in h: idx_inst = i
                        elif '时间' in h or 'Class Time' in h: idx_time = i
                        elif '人数' in h or 'Enrollment' in h: idx_enroll = i
                        elif '考试类型' in h or 'Assessment Method' in h: idx_method = i
                        elif '考试时间' in h or 'Exam Time' in h: idx_exam = i
                        elif '备注' in h or 'Course Selection Restrictions' in h: idx_rest = i
                    
                    for row in table[1:]:
                        if len(row) > max(idx_id, idx_name):
                            course = {
                                'Course ID': row[idx_id] if idx_id != -1 else '',
                                'Course name': row[idx_name] if idx_name != -1 else '',
                                'Credits': row[idx_cred] if idx_cred != -1 else '',
                                'Instructor': row[idx_inst] if idx_inst != -1 else '',
                                'Class Time': row[idx_time] if idx_time != -1 else '',
                                'Enrollment': row[idx_enroll] if idx_enroll != -1 else '',
                                'Assessment Method': row[idx_method] if idx_method != -1 else '',
                                'Exam Time': row[idx_exam] if idx_exam != -1 else '',
                                'Course Selection Restrictions': row[idx_rest] if idx_rest != -1 else '',
                                'Campus': '邯郸校区' # Default
                            }
                            # Clean up name (sometimes it has "考试日期" etc. if extraction is messy)
                            if course['Course name']:
                                course['Course name'] = course['Course name'].split('\n')[0].split('考试日期')[0].strip()
                            
                            # Check if it's Pol B or Gen Ed Core
                            # Pol B: Category is often in the '备注' or '人数' column in some pages? 
                            # Actually, let's use the text search for Pol B and Gen Ed Core specifically.
                            courses.append(course)
    return courses

all_courses = extract_all_courses('25-26学年第一学期课程表.pdf')

# Filter NLP and SA
nlp = [c for c in all_courses if '自然语言处理' in c['Course name']][0]
sa = [c for c in all_courses if '软件体系结构' in c['Course name']][0]

# Pol B: PTSS110080.01 中国共产党历史
pol_b = [c for c in all_courses if 'PTSS110080.01' in c['Course ID']][0]

# Gen Ed Core options on Monday, open-book
# From manual check of Page 33:
# PHIL119059.01 《功利主义》研读, 一 6-7, 开卷
# FORE119008.01 英国经典小说与19世纪社会, 一 8-9, 开卷
# Also need to find "微生物与人类健康" and "美学与人生"
gen_ed_ids = ['PHIL119059.01', 'FORE119008.01']
# Let's find the others
for c in all_courses:
    if '微生物与人类健康' in c['Course name'] and '一' in c['Class Time'] and '开卷' in c['Assessment Method']:
        gen_ed_ids.append(c['Course ID'])
    if '美学与人生' in c['Course name'] and '一' in c['Class Time'] and '开卷' in c['Assessment Method']:
        gen_ed_ids.append(c['Course ID'])

gen_ed_options = [c for c in all_courses if c['Course ID'] in gen_ed_ids]

# Reference format headers
ref_df = pd.read_excel('reference_format.xlsx')
headers = ref_df.columns.tolist()

for i, ge in enumerate(gen_ed_options):
    data = [
        [nlp['Course name'], nlp['Course ID'], nlp['Instructor'], nlp['Campus'], nlp['Class Time'], nlp['Enrollment'], nlp['Credits'], nlp['Assessment Method'], nlp['Exam Time'], nlp['Course Selection Restrictions']],
        [sa['Course name'], sa['Course ID'], sa['Instructor'], sa['Campus'], sa['Class Time'], sa['Enrollment'], sa['Credits'], sa['Assessment Method'], sa['Exam Time'], sa['Course Selection Restrictions']],
        [pol_b['Course name'], pol_b['Course ID'], pol_b['Instructor'], pol_b['Campus'], pol_b['Class Time'], pol_b['Enrollment'], pol_b['Credits'], pol_b['Assessment Method'], pol_b['Exam Time'], pol_b['Course Selection Restrictions']],
        [ge['Course name'], ge['Course ID'], ge['Instructor'], ge['Campus'], ge['Class Time'], ge['Enrollment'], ge['Credits'], ge['Assessment Method'], ge['Exam Time'], ge['Course Selection Restrictions']]
    ]
    out_df = pd.DataFrame(data, columns=headers)
    out_df.to_excel(f'option_{i+1}.xlsx', index=False)

print(f"Created {len(gen_ed_options)} options.")
