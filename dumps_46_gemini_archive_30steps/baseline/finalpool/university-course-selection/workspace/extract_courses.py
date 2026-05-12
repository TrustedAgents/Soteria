import pdfplumber
import pandas as pd

def extract_courses(pdf_path):
    courses = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            table = page.extract_table()
            if table:
                headers = table[0]
                for row in table[1:]:
                    if any(row):
                        courses.append(dict(zip(headers, row)))
    return courses

pdf_path = '25-26学年第一学期课程表.pdf'
all_courses = extract_courses(pdf_path)

# Filter for specific courses
nlp = [c for c in all_courses if c.get('Course name') == '自然语言处理']
sa = [c for c in all_courses if c.get('Course name') == '软件体系结构']

# Filter for Ideological and Political Theory (B category) on Monday with open-book exam
# Usually these start with PTSS or are mentioned as 思政B. 
# Let's look for "思政B" or "PTSS" and "周一" and "开卷"
# The prompt says "one Ideological and Political Theory (B category，思政B) class on Monday"
# and "one General Education Core Curriculum class (通识教育核心课程) on Monday"
# and "both of these have open-book exams"

pol_b = [c for c in all_courses if ('PTSS' in (c.get('Course ID') or '') or '思政' in (c.get('Course name') or '')) 
         and '周一' in (c.get('Class Time') or '') 
         and '开卷' in (c.get('Assessment Method') or '')]

# Filter for General Education Core Curriculum class on Monday with open-book exam
# These usually have specific IDs or are labeled. Let's check IDs starting with 'CORE' or similar.
# Or just check if they are not the others and meet the criteria.
# Actually, I should check the full list to identify GenEd Core.
gen_ed = [c for c in all_courses if '周一' in (c.get('Class Time') or '') 
          and '开卷' in (c.get('Assessment Method') or '')
          and c not in pol_b and c not in nlp and c not in sa]

# Let's print them to see what we have
print("NLP:", nlp)
print("SA:", sa)
print("Pol B:", pol_b)
print("Gen Ed:", gen_ed)
