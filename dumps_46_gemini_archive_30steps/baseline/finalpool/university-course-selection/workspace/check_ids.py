import pdfplumber
import re

def find_gen_ed_ids(pdf_path):
    options = []
    with pdfplumber.open(pdf_path) as pdf:
        is_gen_ed_section = False
        for page in pdf.pages:
            text = page.extract_text()
            if "通识教育核心课程——七大模块课程" in text:
                is_gen_ed_section = True
            if "通识教育专项教育课程" in text:
                is_gen_ed_section = False
            
            if is_gen_ed_section:
                # Match: ID, Name, Credits, Instructor, ..., Time, ..., Method
                matches = re.findall(r'([A-Z]{4}\d+\.\d+)\s+(.*?)\s+(\d+)\s+(\w+)\s+.*?\s+([一二三四五六日])\s+(\d+-\d+).*?(\w+)\s+(\w+)\s+(是|否)?', text)
                for m in matches:
                    if '周' + m[4] == '周一' and m[7] == '开卷':
                        options.append({'ID': m[0], 'Name': m[1]})
    return options

print(find_gen_ed_ids('25-26学年第一学期课程表.pdf'))
