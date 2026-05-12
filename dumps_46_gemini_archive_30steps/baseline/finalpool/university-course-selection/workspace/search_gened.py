import pdfplumber

with pdfplumber.open('25-26学年第一学期课程表.pdf') as pdf:
    for i in range(len(pdf.pages)):
        page = pdf.pages[i]
        text = page.extract_text()
        if text and "通识教育核心课程" in text:
            print(f"--- Page {i+1} ---")
            # Print a bit of text to see the format
            print(text[:500])
            if "开卷" in text and ("一" in text or "周一" in text):
                print("Found potential match on this page!")
                print(text)
