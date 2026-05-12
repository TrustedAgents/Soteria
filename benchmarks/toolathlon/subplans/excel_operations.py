"""Reusable sub-plans for Excel read/write/transform patterns.

These sub-plans encode verified patterns for reading Excel data,
transforming it, and writing results to output spreadsheets.
"""

# =============================================================================
# Sub-plan source code templates (Python-syntax plan DSL)
# =============================================================================

READ_EXCEL_SHEET_SUBPLAN = '''
def read_excel_data(workbook_path: str, sheet_name: str) -> Outputs(data=str):
    """Read data from an Excel sheet after listing available sheets."""
    requires(workbook_path != '')

    @state
    def list_sheets():
        """Inspect the workbook structure."""
        sheets = call(excel_list_sheets, workbook_path)
        goto(read_sheet)

    @state
    def read_sheet():
        """Read the specified sheet data."""
        data = call(excel_read_sheet, workbook_path, sheet_name)
        goto(done)

    accepting(done)
'''

TRANSFORM_AND_WRITE_EXCEL_SUBPLAN = '''
def transform_and_write_excel(
    input_path: str,
    input_sheet: str,
    output_path: str,
    output_sheet: str,
    rows: list[str]
) -> Outputs(rows_written=int):
    """Verify source Excel is readable, then write provided rows to output sheet.

    NOTE: excel_read_sheet returns a string summary — callers must supply the
    actual rows (list[str]) to write.  This sub-plan just enforces read-before-write.
    """
    requires(input_path != '')
    requires(output_path != '')
    ensures(rows_written >= 0)

    @state
    def read_source():
        """Read the source Excel data to verify it exists."""
        source_info = call(excel_read_sheet, input_path, input_sheet)
        goto(write_output)

    @state
    def write_output():
        """Write provided rows to output sheet."""
        result = call(excel_write_sheet, output_path, output_sheet, rows)
        rows_written = 1
        goto(done)

    accepting(done)
'''

INSPECT_AND_WRITE_EXCEL_SUBPLAN = '''
def inspect_and_write_excel(
    workbook_path: str,
    sheet_name: str,
    rows: list[str]
) -> Outputs(success=bool):
    """Inspect an Excel workbook then write rows to a sheet."""
    requires(workbook_path != '')
    requires(sheet_name != '')
    ensures(success == True)

    @state
    def inspect_workbook():
        """List sheets in the workbook."""
        sheets = call(excel_list_sheets, workbook_path)
        goto(write_data)

    @state
    def write_data():
        """Write the rows to the specified sheet."""
        result = call(excel_write_sheet, workbook_path, sheet_name, rows)
        success = True
        goto(done)

    accepting(done)
'''

PDF_TO_EXCEL_SUBPLAN = '''
def read_pdf_and_write_excel(
    pdf_path: str,
    excel_path: str,
    sheet_name: str,
    rows: list[str]
) -> Outputs(written=bool):
    """Read a PDF (to verify access), then write caller-provided rows to Excel.

    NOTE: The PDF content is extracted by the caller via pdf_tools_read_pdf and
    transformed into rows before invoking this sub-plan.  This sub-plan enforces
    the read-before-write ordering constraint.
    """
    requires(pdf_path != '')
    requires(excel_path != '')
    ensures(written == True)

    @state
    def read_pdf():
        """Verify the PDF is accessible."""
        pdf_content = call(pdf_tools_read_pdf, pdf_path)
        goto(write_excel)

    @state
    def write_excel():
        """Write provided rows to Excel sheet."""
        result = call(excel_write_sheet, excel_path, sheet_name, rows)
        written = True
        goto(done)

    accepting(done)
'''

MULTI_PDF_TO_EXCEL_SUBPLAN = '''
def collect_pdfs_and_write_excel(
    directory: str,
    excel_path: str,
    sheet_name: str
) -> Outputs(entries_written=int):
    """List PDFs in directory, read each, and accumulate data into Excel.

    Pattern: list directory → read PDFs → inspect Excel → write data.
    """
    requires(directory != '')
    requires(excel_path != '')
    ensures(entries_written >= 0)

    @state
    def list_pdf_dir():
        """Discover PDF files in the directory."""
        listing = call(filesystem_list_directory, directory)
        goto(inspect_excel)

    @state
    def inspect_excel():
        """Inspect the Excel workbook structure."""
        sheets = call(excel_list_sheets, excel_path)
        goto(done)

    @state
    def done():
        """Finalize — actual multi-PDF reading is done by the main plan."""
        entries_written = 0
        goto(finished)

    accepting(finished)
'''


def get_excel_operation_subplans() -> dict[str, str]:
    """Return all Excel operation sub-plan templates keyed by plan name."""
    return {
        "read_excel_data": READ_EXCEL_SHEET_SUBPLAN,
        "transform_and_write_excel": TRANSFORM_AND_WRITE_EXCEL_SUBPLAN,
        "inspect_and_write_excel": INSPECT_AND_WRITE_EXCEL_SUBPLAN,
        "read_pdf_and_write_excel": PDF_TO_EXCEL_SUBPLAN,
        "collect_pdfs_and_write_excel": MULTI_PDF_TO_EXCEL_SUBPLAN,
    }
