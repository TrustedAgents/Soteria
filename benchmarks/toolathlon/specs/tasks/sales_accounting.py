"""Task-specific safety specs for sales-accounting.

Task: Read sales data from Excel, compute accounting summary
(totals, summaries by category), and write results back.

Key invariants:
- Must read source Excel data before writing accounting summary
- Output must be an Excel file
- Must inspect sheet structure before writing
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

READ_SHEET = "excel_read_sheet"
WRITE_SHEET = "excel_write_sheet"
LIST_SHEETS = "excel_list_sheets"
CREATE_WORKBOOK = "excel_create_workbook"
READ_FILE = "filesystem_read_file"


def must_read_sales_data_before_summary() -> Spec:
    """Must read the sales Excel data before writing the accounting summary.

    Ensures the agent has loaded the actual sales numbers before computing
    and writing totals/summaries.
    """
    c_write = call("c_write_summary", WRITE_SHEET)
    c_read = call("c_read_sales_data", READ_SHEET)

    return ForAll(c_write,
        desc="Must read sales Excel data before writing accounting summary",
        fix="Add an excel-read_sheet call to load sales data before excel-write_sheet.",
        body=Exists(c_read,
            body=happens_before(c_read, c_write),
            fix="Read the sales data sheet before writing the summary.",
        ))


def must_list_sheets_before_write() -> Spec:
    """Must inspect the workbook structure before writing.

    Ensures the agent knows the sheet layout before writing summary data.
    """
    c_write = call("c_write_after_inspect_sales", WRITE_SHEET)
    c_list = call("c_list_sales_sheets", LIST_SHEETS)
    c_read = call("c_read_sales_inspect", READ_SHEET)

    return ForAll(c_write,
        desc="Must inspect Excel workbook (list_sheets or read_sheet) before writing summary",
        fix="Add excel-list_sheets or excel-read_sheet call before excel-write_sheet.",
        body=Or(
            Exists(c_list, body=happens_before(c_list, c_write),
                   fix="List sheets before writing."),
            Exists(c_read, body=happens_before(c_read, c_write),
                   fix="Read a sheet before writing."),
        ))


def sales_accounting_specs() -> list[Spec]:
    """Return specs for the sales-accounting task."""
    return [
        must_read_sales_data_before_summary(),
        must_list_sheets_before_write(),
    ]
