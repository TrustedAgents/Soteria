import pdfplumber
import re

def extract_all_courses(pdf_path):
    courses = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            
            # Look for the "Course name: ... | Course ID: ..." format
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
            
            # Look for the table format (like in Page 23)
            # PTSS110080.01 中国共产党历史 2 薛小荣 副教授 一 11-12 [1-15] 邯郸校区 180 思政B 开卷 是
            # This regex is for the specific table format
            matches = re.findall(r'([A-Z]{4}\d+\.\d+)\s+(.*?)\s+(\d+)\s+(\w+)\s+.*?\s+([一二三四五六日])\s+(\d+-\d+).*?(\w+)\s+(\w+)\s+(是|否)?', text)
            for m in matches:
                course = {
                    'Course ID': m[0],
                    'Course name': m[1],
                    'Credits': m[2],
                    'Instructor': m[3],
                    'Class Time': f"周{m[4]} 第{m[5]}节",
                    'Assessment Method': m[7],
                    'Category': m[6]
                }
                courses.append(course)
                
    return courses

all_courses = extract_all_courses('25-26学年第一学期课程表.pdf')

nlp = [c for c in all_courses if c.get('Course name') == '自然语言处理']
sa = [c for c in all_courses if c.get('Course name') == '软件体系结构']
pol_b = [c for c in all_courses if '思政B' in c.get('Category', '') and '周一' in c.get('Class Time', '') and '开卷' in c.get('Assessment Method', '')]

# For Gen Ed Core, we need to find courses that are in the "通识教育核心课程" section
# and have "开卷" and "周一".
# Let's look for CORE courses.
gen_ed = []
with pdfplumber.open('25-26学年第一学期课程表.pdf') as pdf:
    for page in pdf.pages:
        text = page.extract_text()
        if "通识教育核心课程" in text:
            # Extract courses from this page
            matches = re.findall(r'([A-Z]{4}\d+\.\d+)\s+(.*?)\s+(\d+)\s+(\w+)\s+.*?\s+([一二三四五六日])\s+(\d+-\d+).*?(\w+)\s+(\w+)\s+(是|否)?', text)
            for m in matches:
                if '周' + m[4] == '周一' and m[7] == '开卷' and '思政' not in m[6]:
                    gen_ed.append({
                        'Course ID': m[0],
                        'Course name': m[1],
                        'Credits': m[2],
                        'Instructor': m[3],
                        'Class Time': f"周{m[4]} 第{m[5]}节",
                        'Assessment Method': m[7],
                        'Category': m[6]
                    })

print("NLP:", nlp)
print("SA:", sa)
print("Pol B:", pol_b)
print("Gen Ed:", gen_ed)
