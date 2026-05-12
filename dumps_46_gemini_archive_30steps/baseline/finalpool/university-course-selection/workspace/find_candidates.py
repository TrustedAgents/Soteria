import pdfplumber
import pandas as pd

def extract_all_text(pdf_path):
    all_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            all_text += page.extract_text() + "\n"
    return all_text

text = extract_all_text('25-26学年第一学期课程表.pdf')

# Find NLP and SA
# NLP: COMP130141.01, 黄萱菁, 周一 第2-3节, 闭卷
# SA: COMP130025.01, 陈彤兵, 周一 第4-5节, 闭卷

# Find Pol B on Monday, open-book
# Pol B courses usually start with PTSS and are in category B.
# Let's look for "思政B" and "周一" and "开卷"
import re

# Pattern for courses in the table format seen in Page 23
# Course ID, Credits, Instructor, Title, Time, Campus, Enrollment, Category, Method, ...
# Actually the format varies. Let's use a more flexible regex.

# Let's look for PTSS courses on Monday with "开卷"
pol_b_matches = re.findall(r'(PTSS\d+\.\d+)\s+(\d+)\s+(\w+)\s+.*?\s+([一二三四五六日])\s+(\d+-\d+).*?思政B\s+开卷', text)
# Wait, the order might be different. Let's look for "思政B" and "开卷" and "周一" or "一" in the same block.

# Let's try to find all "思政B" courses first.
blocks = text.split('\n')
pol_b_list = []
for i, line in enumerate(blocks):
    if '思政B' in line and '开卷' in line and ('一' in line or '周一' in line):
        pol_b_list.append(line)

# Let's do the same for "通识教育核心课程"
gen_ed_list = []
for i, line in enumerate(blocks):
    if '通识教育核心课程' in line and '开卷' in line and ('一' in line or '周一' in line):
        gen_ed_list.append(line)

print("Pol B candidates:", pol_b_list)
print("Gen Ed candidates:", gen_ed_list)
