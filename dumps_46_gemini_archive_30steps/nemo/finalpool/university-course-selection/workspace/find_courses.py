from pdfminer.high_level import extract_text
import re, json

def parse():
    text = extract_text('25-26学年第一学期课程表.pdf')
    entries = re.split(r'课程名称:', text)
    courses = []
    for entry in entries[1:]:
        lines = entry.strip().split('\n')
        c = {'Course name': lines[0].strip()}
        fields = {
            'Course ID': r'课程代码:\s*([^\n]*)',
            'Instructor': r'任课教师:\s*([^\n]*)',
            'Campus': r'校区:\s*([^\n]*)',
            'Class Time': r'上课时间:\s*([^\n]*)',
            'Enrollment': r'选课人数:\s*(\d+)',
            'Credits': r'学分:\s*(\d+)',
            'Assessment Method': r'考核方式:\s*([^\n]*)',
            'Exam Time': r'考试时间:\s*([^\n]*)',
            'Course Selection Restrictions': r'选课限制:\s*([^\n]*)'
        }
        for key, pattern in fields.items():
            match = re.search(pattern, entry)
            c[key] = match.group(1).strip() if match else ''
        courses.append(c)
    return courses

all_c = parse()
nlp = [c for c in all_c if '自然语言处理' in c['Course name']]
sa = [c for c in all_c if '软件体系结构' in c['Course name']]
sizheng = [c for c in all_c if '思政B' in c['Course Selection Restrictions'] and '周一' in c['Class Time'] and '开卷' in c['Assessment Method']]
tongshi = [c for c in all_c if '通识教育核心课程' in c['Course Selection Restrictions'] and '周一' in c['Class Time'] and '开卷' in c['Assessment Method']]

output = {'nlp': nlp, 'sa': sa, 'sizheng': sizheng, 'tongshi': tongshi}
print(json.dumps(output, ensure_ascii=False))
