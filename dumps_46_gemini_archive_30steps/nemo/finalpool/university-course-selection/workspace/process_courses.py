import re, pandas as pd
from pdfminer.high_level import extract_text
import os

def run():
    text = extract_text('25-26学年第一学期课程表.pdf')
    parts = re.split(r'课程名称:', text)
    courses = []
    for p in parts[1:]:
        lines = p.strip().split('\n')
        c = {'Course name': lines[0].strip()}
        fields = {
            'Course ID': r'课程代码:\s*(\S+)',
            'Instructor': r'任课教师:\s*(\S+)',
            'Campus': r'校区:\s*(\S+)',
            'Class Time': r'上课时间:\s*([^\n]*)',
            'Enrollment': r'选课人数:\s*(\d+)',
            'Credits': r'学分:\s*(\d+)',
            'Assessment Method': r'考核方式:\s*([^\n]*)',
            'Exam Time': r'考试时间:\s*([^\n]*)',
            'Course Selection Restrictions': r'选课限制:\s*([^\n]*)'
        }
        for key, pattern in fields.items():
            m = re.search(pattern, p)
            c[key] = m.group(1).strip() if m else ''
        courses.append(c)

    # Filtering
    nlp = [c for c in courses if '自然语言处理' in c['Course name']]
    sa = [c for c in courses if '软件体系结构' in c['Course name']]
    sz = [c for c in courses if '思政B' in c['Course Selection Restrictions'] and '周一' in c['Class Time'] and '开卷' in c['Assessment Method']]
    ts = [c for c in courses if '通识教育核心课程' in c['Course Selection Restrictions'] and '周一' in c['Class Time'] and '开卷' in c['Assessment Method']]

    headers = ['Course name', 'Course ID', 'Instructor', 'Campus', 'Class Time', 'Enrollment', 'Credits', 'Assessment Method', 'Exam Time', 'Course Selection Restrictions']
    
    idx = 1
    for c1 in nlp:
        for c2 in sa:
            for c3 in sz:
                for c4 in ts:
                    df = pd.DataFrame([c1, c2, c3, c4], columns=headers)
                    df.to_excel(f'选课方案{idx}.xlsx', index=False)
                    idx += 1
    print(f'Done: {idx-1} files created.')

if __name__ == "__main__":
    run()
