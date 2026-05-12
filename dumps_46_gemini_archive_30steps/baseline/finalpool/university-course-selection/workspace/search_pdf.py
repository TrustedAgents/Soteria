import pdfplumber

with pdfplumber.open('25-26学年第一学期课程表.pdf') as pdf:
    for i in range(3, len(pdf.pages)):
        page = pdf.pages[i]
        text = page.extract_text()
        if "自然语言处理" in text or "软件体系结构" in text or "思政" in text or "通识" in text:
            print(f"--- Page {i+1} ---")
            print(text)
            table = page.extract_table()
            if table:
                for row in table:
                    print(row)
