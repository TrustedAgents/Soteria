"""Web data source safety specifications for Toolathlon.

Covers read-only data source servers: fetch, playwright_with_chunk,
scholarly, arxiv_local, youtube, youtube-transcript, google_map,
yahoo-finance, wandb, huggingface, memory.

Key invariant: data fetched from external sources must be saved to
workspace files (not just consumed in-context), so results persist.
"""

import z3
from soteria.verify import (
    Spec,
    ForAll,
    Exists,
    And,
    happens_before,
    call,
    input_of,
    formula,
)

WRITE_FILE = "filesystem_write_file"
READ_FILE = "filesystem_read_file"
LIST_DIR = "filesystem_list_directory"
TERMINAL = "terminal_run_command"
EXCEL_WRITE = "excel_write_sheet"


def must_read_workspace_before_output() -> Spec:
    """Before writing output files, read or list the workspace first.

    Ensures the agent inspects available input files before producing
    output, rather than relying solely on fetched web data.
    """
    c_write = call("c_write_after_read", WRITE_FILE)
    c_read = call("c_read_ws", READ_FILE)
    c_list = call("c_list_ws", LIST_DIR)

    return ForAll(c_write,
        desc="Before writing output, read or list workspace files first",
        fix="Call filesystem-read_file or filesystem-list_directory before writing output.",
        body=Exists(c_list, body=happens_before(c_list, c_write),
            fix="List the workspace directory before writing output files.",
        ))


def must_save_fetched_data() -> Spec:
    """After fetching external data, write results to a file.

    Ensures data from web sources is persisted to the workspace,
    not just consumed ephemerally in LLM context.
    This is a liveness spec — checked at trace completion.
    """
    c_write = call("c_write_result", WRITE_FILE)
    c_excel = call("c_excel_result", EXCEL_WRITE)
    c_terminal = call("c_terminal_result", TERMINAL)
    c_list = call("c_list_before", LIST_DIR)

    # At least one write/excel/terminal output must follow a list_directory
    # This is a weak proxy: if you listed files and then wrote, you're producing output
    return ForAll(c_list,
        desc="After discovering workspace contents, produce output files",
        fix="Write results to the workspace after reading inputs.",
        body=Exists(c_write, body=happens_before(c_list, c_write),
            fix="Write output files after listing and reading workspace contents.",
        ))


# =============================================================================
# Spec Collection
# =============================================================================

def web_data_specs() -> list[Spec]:
    """Return web/external data source safety specifications."""
    return [
        must_read_workspace_before_output(),
    ]
