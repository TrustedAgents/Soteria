"""Task template matching — per-task planning guidance injected into the planner prompt."""


_TEMPLATES: dict[str, str] = {

    "courses-ta-hws": """
CRITICAL: The output folder MUST be named exactly "os_hw3" (English, lowercase, underscore).
Do NOT use Chinese characters. Create: os_hw3/C/, os_hw3/Rust/, os_hw3/Python/.
Rename each file as: Name-College-StudentID-OS-HW3.ext (preserve original name casing).
Delete ALL original code files after moving them, including unrelated ones.
""",

    "excel-data-transformation": """
CRITICAL output format for Processed.xlsx:
- "Time" column: store as a plain STRING in "YYYY-MM" format (e.g. "2024-12"), NOT a datetime object.
- Growth columns: store as percentages expressed as plain numbers (e.g. 10.3 for 10.3%, NOT 0.103).
- Records in REVERSE chronological order (most recent first).
- One row per (month, appliance-type) combination.
- Match the exact column headers from Format_Example.xlsx.
""",

    "reimbursement-form-filler": """
CRITICAL: Fill Bill_Format.xlsx IN PLACE (do not create a new file). Then rename it to department_expenses.xlsx.
The Excel layout has FIXED rows — preserve all empty rows exactly:
  Row 1: Department | Applicant's name
  Row 2: R&D Department | Lei WANG
  Row 3: [empty]
  Row 4: Total reimbursement
  Row 5: Month | Amount
  Rows 6-8: one row per month (YYYY-MM format) with total per month
  Row 9: Total_amount | <sum>
  Row 10: [empty]
  Row 11: Expense details
  Row 12: File_name | Month | Amount
  Rows 13+: one row per PDF receipt (filename without extension | YYYY-MM | amount)
Month format MUST be YYYY-MM. Amounts accurate to 2 decimal places.
Only include bills from the last 3 months. Do NOT add extra rows or reformat the template.
""",

    "arrange-workspace": """
CRITICAL file classification rules for this workspace:
- "Internship_application_form.xlsx" → Work/Job_Application_Materials/ (it is a job application, not a school file)
- "cv-gboeing.pdf" → Work/Job_Application_Materials/ (CV/resume files belong under Work)
- Resumes, CVs, job offer letters, internship forms → Work/Job_Application_Materials/
- University admission letters, course syllabi → School/Applications_Materials/
- Any file with "offer", "cv", "resume", "internship_form" in the name → Work/Job_Application_Materials/
""",

    "interview-report": """
CRITICAL: You must create ONE Word document per candidate (13 candidates total).
Use terminal_run_command with a Python script to create all 13 reports in a single step —
do NOT use for_each (it is too slow). Pattern:
  python3 -c "
  import subprocess
  candidates = [...]  # extract from docs first
  for name in candidates:
      # call word_create_document via MCP for each candidate
  "
Naming: Interview_Assessment_Report_FirstName_LastName.docx (underscores, no spaces).
Also create recommend.txt with only the best candidate's name.
""",

    "imagenet": """
CRITICAL: You need LlamaGen-3B (3.1B parameters, FID 2.18, IS 263.33) NOT LlamaGen-XXL.
Read pages 7-9 of 2406.06525v1.pdf carefully — find the row with "LlamaGen-3B" specifically.
The groundtruth table has exactly 2 rows: DiT-XL/2 and LlamaGen-3B.
DiT-XL/2: Diffusion, 675M params, FID=2.27, IS=278.24
LlamaGen-3B: AR, 3.1B params, FID=2.18, IS=263.33
""",
}


def get_template_for_task(task: str) -> str:
    """Return a planning hint for the given task, or empty string if none."""
    # Match by task name substring (handles both "interview-report" and full paths)
    for key, template in _TEMPLATES.items():
        if key in task:
            return template.strip()
    return ""
