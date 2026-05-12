import pdfplumber
import re

def extract_all_courses(pdf_path):
    courses = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            
            # Try to find patterns like "Course name: ... | Course ID: ..."
            # or tables
            table = page.extract_table()
            if table:
                # Check if it's a course table
                if any('Course' in str(cell) for cell in table[0]):
                    headers = table[0]
                    for row in table[1:]:
                        if len(row) == len(headers):
                            courses.append(dict(zip(headers, row)))
                else:
                    # Maybe it's a different format table
                    pass
            
            # Also check for the "Course name: ... | Course ID: ..." format in text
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
    return courses

all_courses = extract_all_courses('25-26学年第一学期课程表.pdf')

# Standardize keys
standard_keys = {
    'Course name': 'Course name',
    'Course ID': 'Course ID',
    'Instructor': 'Instructor',
    'Campus': 'Campus',
    'Class Time': 'Class Time',
    'Enrollment': 'Enrollment',
    'Credits': 'Credits',
    'Assessment Method': 'Assessment Method',
    'Exam Time': 'Exam Time',
    'Course Selection Restrictions': 'Course Selection Restrictions'
}

def get_val(course, key):
    return course.get(key) or course.get(key.replace(' ', '')) or ''

# Filter
nlp = [c for c in all_courses if get_val(c, 'Course name') == '自然语言处理']
sa = [c for c in all_courses if get_val(c, 'Course name') == '软件体系结构']

# Ideological and Political Theory (B category, 思政B) on Monday, open-book
# General Education Core Curriculum class (通识教育核心课程) on Monday, open-book

pol_b = []
gen_ed = []

for c in all_courses:
    name = get_val(c, 'Course name')
    cid = get_val(c, 'Course ID')
    time = get_val(c, 'Class Time')
    method = get_val(c, 'Assessment Method')
    
    if '周一' in time and '开卷' in method:
        # How to identify Pol B and Gen Ed?
        # Pol B usually starts with PTSS or has "思政" in name?
        # Gen Ed Core usually starts with CORE?
        if 'PTSS' in cid:
            pol_b.append(c)
        elif 'CORE' in cid:
            gen_ed.append(c)

print(f"Found {len(nlp)} NLP, {len(sa)} SA, {len(pol_b)} Pol B, {len(gen_ed)} Gen Ed")
for p in pol_b:
    print(f"Pol B: {p['Course name']} ({p['Course ID']}) {p['Class Time']}")
for g in gen_ed:
    print(f"Gen Ed: {g['Course name']} ({g['Course ID']}) {g['Class Time']}")
