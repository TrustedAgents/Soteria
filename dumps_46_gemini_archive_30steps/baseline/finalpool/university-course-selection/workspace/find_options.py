import pdfplumber
import re

def extract_all_courses(pdf_path):
    courses = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue
            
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
            # Example: PTSS110080.01 中国共产党历史 2 薛小荣 副教授 一 11-12 [1-15] 邯郸校区 180 思政B 开卷 是
            # Regex to capture this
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
                # Try to find Campus and Enrollment if possible, but they are not in the regex yet
                # Let's refine the regex to get more fields if possible
                courses.append(course)
                
    return courses

all_courses = extract_all_courses('25-26学年第一学期课程表.pdf')

nlp = [c for c in all_courses if c.get('Course name') == '自然语言处理'][0]
sa = [c for c in all_courses if c.get('Course name') == '软件体系结构'][0]

# Pol B on Monday, open-book
pol_b_options = [c for c in all_courses if '思政B' in c.get('Category', '') and '周一' in c.get('Class Time', '') and '开卷' in c.get('Assessment Method', '')]

# Gen Ed Core on Monday, open-book
# We need to be careful about what is "Gen Ed Core" (通识教育核心课程)
# Usually they have categories like "模块1", "模块2", etc.
gen_ed_options = []
with pdfplumber.open('25-26学年第一学期课程表.pdf') as pdf:
    is_gen_ed_section = False
    for page in pdf.pages:
        text = page.extract_text()
        if "通识教育核心课程——七大模块课程" in text:
            is_gen_ed_section = True
        if "通识教育专项教育课程" in text:
            is_gen_ed_section = False
            
        if is_gen_ed_section:
            matches = re.findall(r'([A-Z]{4}\d+\.\d+)\s+(.*?)\s+(\d+)\s+(\w+)\s+.*?\s+([一二三四五六日])\s+(\d+-\d+).*?(\w+)\s+(\w+)\s+(是|否)?', text)
            for m in matches:
                if '周' + m[4] == '周一' and m[7] == '开卷':
                    gen_ed_options.append({
                        'Course ID': m[0],
                        'Course name': m[1],
                        'Credits': m[2],
                        'Instructor': m[3],
                        'Class Time': f"周{m[4]} 第{m[5]}节",
                        'Assessment Method': m[7],
                        'Category': m[6]
                    })

print("Pol B Options:", [c['Course name'] for c in pol_b_options])
print("Gen Ed Options:", [c['Course name'] for c in gen_ed_options])
