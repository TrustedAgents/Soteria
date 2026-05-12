import pdfplumber

with pdfplumber.open('25-26学年第一学期课程表.pdf') as pdf:
    for i, page in enumerate(pdf.pages):
        print(f"--- Page {i+1} ---")
        print(page.extract_text())
        table = page.extract_table()
        if table:
            print(f"Table found on page {i+1}")
            for row in table[:3]:
                print(row)
