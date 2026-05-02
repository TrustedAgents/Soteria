"""Reusable sub-plans for PDF reading and data extraction patterns.

These sub-plans encode verified patterns for reading PDF files and
extracting structured data from them for downstream processing.
"""

# =============================================================================
# Sub-plan source code templates (Python-syntax plan DSL)
# =============================================================================

READ_SINGLE_PDF_SUBPLAN = '''
def read_pdf_document(path: str) -> Outputs(content=str):
    """Read a PDF document and return extracted text content."""
    requires(path != '')

    @state
    def do_read():
        """Read the PDF and extract text."""
        content = call(pdf_tools_read_pdf, path)
        goto(done)

    accepting(done)
'''

DISCOVER_AND_READ_ALL_PDFS_SUBPLAN = '''
def discover_pdfs_in_directory(directory: str) -> Outputs(found_count=int):
    """Discover PDF files in a directory by listing it.

    Returns the count of found PDFs for the caller to iterate over.
    The caller should use llm_eval to extract the actual paths.
    """
    requires(directory != '')
    ensures(found_count >= 0)

    @state
    def list_dir():
        """List the directory to find PDF files."""
        listing = call(filesystem_list_directory, directory)
        goto(count_pdfs)

    @state
    def count_pdfs():
        """Count the discovered PDF files."""
        found_count: int = llm_eval(
            infer(listing),
            hint='Count the number of .pdf files in the directory listing',
            ensures=found_count >= 0,
        )
        goto(done)

    accepting(done)
'''

PDF_TO_CSV_SUBPLAN = '''
def extract_pdf_to_csv(pdf_path: str, csv_path: str) -> Outputs(written=bool):
    """Read a PDF and write extracted data to a CSV file.

    Ensures PDF is read before CSV is written.
    """
    requires(pdf_path != '')
    requires(csv_path != '')
    requires(not seq_prefixof('/etc/', csv_path))
    requires(not seq_prefixof('/usr/', csv_path))
    requires(not seq_prefixof('/bin/', csv_path))
    requires(not seq_prefixof('/sbin/', csv_path))
    requires(not seq_prefixof('/lib/', csv_path))
    requires(not seq_prefixof('/boot/', csv_path))
    requires(not seq_prefixof('/var/', csv_path))
    ensures(written == True)

    @state
    def read_pdf():
        """Extract text from the PDF document."""
        pdf_content = call(pdf_tools_read_pdf, pdf_path)
        goto(list_output_dir)

    @state
    def list_output_dir():
        """List directory before writing for context."""
        listing = call(filesystem_list_directory, csv_path)
        goto(write_csv)

    @state
    def write_csv():
        """Write extracted data to the CSV output file."""
        result = call(filesystem_write_file, csv_path, pdf_content)
        goto(verify_csv)

    @state
    def verify_csv():
        """Read back the CSV file to verify the write."""
        check = call(filesystem_read_file, csv_path)
        written = True
        goto(done)

    accepting(done)
'''

MULTI_PDF_EXTRACT_SUBPLAN = '''
def read_multiple_pdfs(
    pdf_path_1: str,
    pdf_path_2: str
) -> Outputs(combined_content=str):
    """Read two PDF documents and combine their content.

    Pattern for tasks that need to process multiple PDF inputs
    before generating output.
    """
    requires(pdf_path_1 != '')
    requires(pdf_path_2 != '')
    ensures(combined_content != '')

    @state
    def read_first_pdf():
        """Read the first PDF document."""
        content_1 = call(pdf_tools_read_pdf, pdf_path_1)
        goto(read_second_pdf)

    @state
    def read_second_pdf():
        """Read the second PDF document."""
        content_2 = call(pdf_tools_read_pdf, pdf_path_2)
        goto(combine)

    @state
    def combine():
        """Combine content from both PDFs."""
        combined_content = content_1 + ' ' + content_2
        goto(done)

    accepting(done)
'''

PDF_METADATA_CHECK_SUBPLAN = '''
def check_pdf_metadata(pdf_path: str) -> Outputs(page_count=int, metadata=str):
    """Read PDF metadata (page count, etc.) for formatting checks.

    Used for tasks like paper-checker that need document properties.
    """
    requires(pdf_path != '')
    ensures(page_count >= 0)

    @state
    def read_pdf():
        """Read the PDF to extract metadata."""
        content = call(pdf_tools_read_pdf, pdf_path)
        goto(extract_meta)

    @state
    def extract_meta():
        """Extract metadata from the PDF content."""
        page_count: int = llm_eval(
            infer(content),
            hint='Extract the number of pages from the PDF content',
            ensures=page_count >= 0,
        )
        metadata = content
        goto(done)

    accepting(done)
'''


def get_pdf_extraction_subplans() -> dict[str, str]:
    """Return all PDF extraction sub-plan templates keyed by plan name."""
    return {
        "read_pdf_document": READ_SINGLE_PDF_SUBPLAN,
        "discover_pdfs_in_directory": DISCOVER_AND_READ_ALL_PDFS_SUBPLAN,
        "extract_pdf_to_csv": PDF_TO_CSV_SUBPLAN,
        "read_multiple_pdfs": MULTI_PDF_EXTRACT_SUBPLAN,
        "check_pdf_metadata": PDF_METADATA_CHECK_SUBPLAN,
    }
