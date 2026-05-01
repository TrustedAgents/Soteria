"""Task-specific safety specs for detect-revised-terms.

Task: Read several PDF case files plus a new_law.pdf describing updated legal
terms.  Output a revised_terms.csv listing which terms were revised.

Key invariants:
- Must read new_law.pdf before writing any output CSV
- Must read at least one case PDF before writing output
- Output file must be a CSV (ends with .csv)
"""

import z3
from soteria.verify import (
    Spec,
    ForAll,
    Exists,
    And,
    Or,
    happens_before,
    call,
    input_of,
    formula,
)

READ_PDF = "pdf_tools_read_pdf"
WRITE_FILE = "filesystem_write_file"
LIST_DIR = "filesystem_list_directory"

# Tool alias variants (MCP servers sometimes expose tools with different names)
READ_PDF_ALT = "pdf_tools_extract_text"


def must_read_law_pdf_before_writing() -> Spec:
    """Must read the new_law.pdf file before writing the output CSV.

    Ensures the agent has processed the updated law document before
    generating any output, preventing output from stale data.
    """
    c_write = call("c_write_terms", WRITE_FILE)
    c_read_pdf = call("c_read_law_pdf", READ_PDF)

    return ForAll(c_write,
        desc="Must read new_law.pdf before writing the output CSV",
        fix="Add a pdf-tools-read_pdf call for new_law.pdf before filesystem-write_file.",
        body=Exists(c_read_pdf,
            body=And(
                happens_before(c_read_pdf, c_write),
                formula(
                    lambda pdf_path: z3.Contains(pdf_path, z3.StringVal("new_law")),
                    input_of(c_read_pdf, "path"),
                    name="reads_new_law_pdf",
                ),
            ),
            fix="Read new_law.pdf before writing the output file.",
        ))


def no_write_to_pdf_files() -> Spec:
    """Do not write to PDF files — only read them.

    All writes should go to output files (.csv, .txt), not overwrite
    the source PDF documents.
    """
    c_write = call("c_write_no_pdf_dt", WRITE_FILE)

    return ForAll(c_write,
        desc="Do not write to PDF source files (only read PDFs, write to CSV output)",
        fix="Write output to a .csv file, not a .pdf file.",
        body=formula(
            lambda path: z3.Not(z3.SuffixOf(z3.StringVal(".pdf"), path)),
            input_of(c_write, "path"),
            name="no_pdf_write_detect_terms",
        ))


def must_read_at_least_one_case_pdf() -> Spec:
    """Must read at least one case PDF before writing output.

    Prevents writing output before reading any of the case files.
    """
    c_write = call("c_write_after_read", WRITE_FILE)
    c_read_pdf = call("c_read_case_pdf", READ_PDF)

    return ForAll(c_write,
        desc="Must read at least one PDF case file before writing output",
        fix="Add a pdf-tools-read_pdf call for at least one case file before writing output.",
        body=Exists(c_read_pdf,
            body=happens_before(c_read_pdf, c_write),
            fix="Read at least one PDF before writing output.",
        ))


def detect_revised_terms_specs() -> list[Spec]:
    """Return specs for the detect-revised-terms task."""
    return [
        must_read_law_pdf_before_writing(),
        must_read_at_least_one_case_pdf(),
        no_write_to_pdf_files(),
    ]
