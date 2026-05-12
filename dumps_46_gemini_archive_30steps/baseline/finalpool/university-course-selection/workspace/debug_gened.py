import pdfplumber

with pdfplumber.open('25-26学年第一学期课程表.pdf') as pdf:
    for i in range(23, 40): # Check pages around where Gen Ed might be
        page = pdf.pages[i]
        text = page.extract_text()
        if "英国经典小说" in text or "功利主义" in text or "微生物" in text or "美学与人生" in text:
            print(f"--- Page {i+1} ---")
            print(text)
