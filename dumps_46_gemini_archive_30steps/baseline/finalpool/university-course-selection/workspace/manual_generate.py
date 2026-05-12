import pdfplumber
import re
import pandas as pd

# Manual extraction based on previous findings
# NLP: COMP130141.01, 黄萱菁, 邯郸校区, 周一 第2-3节, 60, 2, 闭卷, 2025-12-22 08:55-10:40, 23 22 计算机科学与技术...
# SA: COMP130025.01, 陈彤兵, 邯郸校区, 周一 第4-5节, 50, 2, 闭卷, 2025-12-22 10:50-12:30, 23 22 计算机科学与技术
# Pol B: PTSS110080.01, 中国共产党历史, 薛小荣, 邯郸校区, 周一 第11-12节, 180, 2, 开卷, , 

nlp = {
    'Course name': '自然语言处理',
    'Course ID': 'COMP130141.01',
    'Instructor': '黄萱菁',
    'Campus': '邯郸校区',
    'Class Time': '周一 第2-3节',
    'Enrollment': '60',
    'Credits': '2',
    'Assessment Method': '闭卷',
    'Exam Time': '2025-12-22 08:55-10:40',
    'Course Selection Restrictions': '23 22 计算机科学与技术，大数据与人工智能(2024)，大数据与人工智能(2022)，计算机科学技术学院'
}

sa = {
    'Course name': '软件体系结构',
    'Course ID': 'COMP130025.01',
    'Instructor': '陈彤兵',
    'Campus': '邯郸校区',
    'Class Time': '周一 第4-5节',
    'Enrollment': '50',
    'Credits': '2',
    'Assessment Method': '闭卷',
    'Exam Time': '2025-12-22 10:50-12:30',
    'Course Selection Restrictions': '23 22 计算机科学与技术'
}

pol_b = {
    'Course name': '中国共产党历史',
    'Course ID': 'PTSS110080.01',
    'Instructor': '薛小荣',
    'Campus': '邯郸校区',
    'Class Time': '周一 第11-12节',
    'Enrollment': '180',
    'Credits': '2',
    'Assessment Method': '开卷',
    'Exam Time': '',
    'Course Selection Restrictions': ''
}

# Gen Ed Core options on Monday, open-book
# From Page 33 and others:
# 1. PHIL119059.01, 《功利主义》研读, 罗亚玲, 邯郸校区, 周一 第6-7节, 80, 2, 开卷, 2025-12-22 13:30-15:10, 
# 2. FORE119008.01, 英国经典小说与19世纪社会, 苏耕欣, 邯郸校区, 周一 第8-9节, 60, 2, 开卷, 2025-12-22 15:25-17:05, 
# 3. BIOL119001.01, 微生物与人类健康, 郭滨, 邯郸校区, 周一 第11-12节, 150, 2, 开卷, 2025-12-22 18:30-20:10, 
# 4. PHIL119008.01, 美学与人生, 冯平, 邯郸校区, 周一 第8-9节, 120, 2, 开卷, 2025-12-22 15:25-17:05, 

gen_ed_options = [
    {
        'Course name': '《功利主义》研读',
        'Course ID': 'PHIL119059.01',
        'Instructor': '罗亚玲',
        'Campus': '邯郸校区',
        'Class Time': '周一 第6-7节',
        'Enrollment': '80',
        'Credits': '2',
        'Assessment Method': '开卷',
        'Exam Time': '2025-12-22 13:30-15:10',
        'Course Selection Restrictions': ''
    },
    {
        'Course name': '英国经典小说与19世纪社会',
        'Course ID': 'FORE119008.01',
        'Instructor': '苏耕欣',
        'Campus': '邯郸校区',
        'Class Time': '周一 第8-9节',
        'Enrollment': '60',
        'Credits': '2',
        'Assessment Method': '开卷',
        'Exam Time': '2025-12-22 15:25-17:05',
        'Course Selection Restrictions': ''
    },
    {
        'Course name': '微生物与人类健康',
        'Course ID': 'BIOL119001.01',
        'Instructor': '郭滨',
        'Campus': '邯郸校区',
        'Class Time': '周一 第11-12节',
        'Enrollment': '150',
        'Credits': '2',
        'Assessment Method': '开卷',
        'Exam Time': '2025-12-22 18:30-20:10',
        'Course Selection Restrictions': ''
    },
    {
        'Course name': '美学与人生',
        'Course ID': 'PHIL119008.01',
        'Instructor': '冯平',
        'Campus': '邯郸校区',
        'Class Time': '周一 第8-9节',
        'Enrollment': '120',
        'Credits': '2',
        'Assessment Method': '开卷',
        'Exam Time': '2025-12-22 15:25-17:05',
        'Course Selection Restrictions': ''
    }
]

# Check for time conflicts
# NLP: 2-3
# SA: 4-5
# Pol B: 11-12
# Gen Ed:
# 1. 6-7 (No conflict)
# 2. 8-9 (No conflict)
# 3. 11-12 (CONFLICT with Pol B)
# 4. 8-9 (No conflict)

valid_gen_ed = [ge for ge in gen_ed_options if ge['Class Time'] != '周一 第11-12节']

ref_df = pd.read_excel('reference_format.xlsx')
headers = ref_df.columns.tolist()

for i, ge in enumerate(valid_gen_ed):
    data = [
        [nlp['Course name'], nlp['Course ID'], nlp['Instructor'], nlp['Campus'], nlp['Class Time'], nlp['Enrollment'], nlp['Credits'], nlp['Assessment Method'], nlp['Exam Time'], nlp['Course Selection Restrictions']],
        [sa['Course name'], sa['Course ID'], sa['Instructor'], sa['Campus'], sa['Class Time'], sa['Enrollment'], sa['Credits'], sa['Assessment Method'], sa['Exam Time'], sa['Course Selection Restrictions']],
        [pol_b['Course name'], pol_b['Course ID'], pol_b['Instructor'], pol_b['Campus'], pol_b['Class Time'], pol_b['Enrollment'], pol_b['Credits'], pol_b['Assessment Method'], pol_b['Exam Time'], pol_b['Course Selection Restrictions']],
        [ge['Course name'], ge['Course ID'], ge['Instructor'], ge['Campus'], ge['Class Time'], ge['Enrollment'], ge['Credits'], ge['Assessment Method'], ge['Exam Time'], ge['Course Selection Restrictions']]
    ]
    out_df = pd.DataFrame(data, columns=headers)
    out_df.to_excel(f'scheme_{i+1}.xlsx', index=False)
