import pdfplumber
import re
import pandas as pd

def get_full_course_info(pdf_path, target_ids):
    results = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text: continue
            
            # Check for Format 1
            lines = text.split('\n')
            for line in lines:
                if 'Course ID:' in line:
                    cid_match = re.search(r'Course ID:\s*([\w.]+)', line)
                    if cid_match:
                        cid = cid_match.group(1)
                        if cid in target_ids:
                            parts = line.split(' | ')
                            course = {}
                            for part in parts:
                                if ':' in part:
                                    k, v = part.split(':', 1)
                                    course[k.strip()] = v.strip()
                            results[cid] = course

            # Check for Format 2 (Table)
            # We need to capture all columns for the reference format
            # Course ID, Course name, Credits, Instructor, Title, Time, Classroom, Enrollment, Category, Method, Exam Time, ...
            # The reference format has: Course Name, Course ID, Instructor, Campus, Class Time, Enrollment, Credits, Assessment Method, Exam Time, Course Selection Restrictions
            
            # Let's use a more robust table extraction for these pages
            table = page.extract_table()
            if table:
                headers = table[0]
                # Find which column is Course ID
                cid_col = -1
                for idx, h in enumerate(headers):
                    if h and ('Course ID' in h or '选课序号' in h or '课程代码' in h):
                        cid_col = idx
                        break
                
                if cid_col != -1:
                    for row in table[1:]:
                        if row[cid_col] in target_ids:
                            # Map row to reference format
                            # This is tricky because headers differ.
                            # Let's manually map based on the known table structure for Pol B / Gen Ed
                            # [选课序号, 课程名称, 学分, 教师, 职称, 时间, 教室, 人数, 备注, 考试时间, 考试类型, 含A+, 开课院系]
                            # 0: ID, 1: Name, 2: Credits, 3: Instructor, 5: Time, 7: Enrollment, 10: Method, 9: Exam Time
                            cid = row[0]
                            results[cid] = {
                                'Course name': row[1],
                                'Course ID': row[0],
                                'Instructor': row[3],
                                'Campus': '邯郸校区', # Most are Handan, or extract from Classroom
                                'Class Time': row[5],
                                'Enrollment': row[7],
                                'Credits': row[2],
                                'Assessment Method': row[10],
                                'Exam Time': row[9],
                                'Course Selection Restrictions': row[8]
                            }
    return results

target_ids = ['COMP130141.01', 'COMP130025.01', 'PTSS110080.01', 'ENGL110051.01', 'PHIL110147.01', 'BIOL110037.01', 'PHIL110012.01']
# Wait, I need to get the IDs for the Gen Ed options.
# From previous run:
# Pol B: PTSS110080.01
# Gen Ed: 
# '英国经典小说与19世纪社会' -> ENGL110051.01 (I'll verify these IDs)
# '《功利主义》研读' -> PHIL110147.01
# '微生物与人类健康' -> BIOL110037.01
# '美学与人生' -> PHIL110012.01

# Let's run a script to get the IDs correctly.
