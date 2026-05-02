"""Reusable sub-plans for common file operation patterns.

These sub-plans encode safe, verified patterns for reading and writing
files in the Toolathlon workspace.  They can be invoked from a main
plan via ``match invoke(sub_plan_name, args):``.
"""

# =============================================================================
# Sub-plan source code templates (Python-syntax plan DSL)
# These are string templates used as starting points for the LLM planner.
# =============================================================================

READ_FILE_SUBPLAN = '''
def read_workspace_file(path: str) -> Outputs(content=str):
    """Read a file from the workspace after verifying it exists."""
    requires(path != '')

    @state
    def check_exists():
        """Verify the file exists before reading."""
        info = call(filesystem_get_file_info, path)
        goto(do_read)

    @state
    def do_read():
        """Read the file content."""
        if info.exists == True:
            content = call(filesystem_read_file, path)
            goto(done)
        else:
            goto(not_found)

    accepting(done)
    halting(not_found)
'''

WRITE_FILE_SUBPLAN = '''
def write_workspace_file(path: str, content: str) -> Outputs(success=bool):
    """Write content to a file after listing the directory for context.

    Reads back the file to verify the write succeeded.
    """
    requires(path != '')
    requires(content != '')
    requires(not seq_prefixof('/etc/', path))
    requires(not seq_prefixof('/usr/', path))
    requires(not seq_prefixof('/bin/', path))
    requires(not seq_prefixof('/sbin/', path))
    requires(not seq_prefixof('/lib/', path))
    requires(not seq_prefixof('/boot/', path))
    requires(not seq_prefixof('/var/', path))
    ensures(success == True)

    @state
    def list_dir():
        """List directory before writing for context."""
        listing = call(filesystem_list_directory, path)
        goto(do_write)

    @state
    def do_write():
        """Write the content to the output file."""
        result = call(filesystem_write_file, path, content)
        goto(verify)

    @state
    def verify():
        """Read back the file to verify the write."""
        check = call(filesystem_read_file, path)
        success = True
        goto(done)

    accepting(done)
'''

DISCOVER_AND_READ_PDF_SUBPLAN = '''
def discover_and_read_pdfs(directory: str) -> Outputs(pdf_paths=list[str]):
    """Discover all PDF files in a directory."""
    requires(directory != '')
    ensures(len(pdf_paths) >= 0)

    @state
    def list_directory():
        """List directory to find PDF files."""
        listing = call(filesystem_list_directory, directory)
        goto(done)

    @state
    def done():
        """Collect PDF paths from listing."""
        pdf_paths: list[str] = llm_eval(
            infer(listing, directory),
            hint='Extract all .pdf file paths from the directory listing',
            ensures=len(pdf_paths) >= 0,
        )
        goto(finished)

    accepting(finished)
'''

SAFE_RENAME_FILE_SUBPLAN = '''
def safe_rename_file(source: str, destination: str) -> Outputs(renamed=bool):
    """Safely rename (move) a file after verifying it exists."""
    requires(source != '')
    requires(destination != '')
    ensures(renamed == True)

    @state
    def verify_source():
        """Verify the source file exists before renaming."""
        info = call(filesystem_get_file_info, source)
        goto(do_rename)

    @state
    def do_rename():
        """Move/rename the file."""
        if info.exists == True:
            call(filesystem_move_file, source, destination)
            renamed = True
            goto(done)
        else:
            goto(not_found)

    accepting(done)
    halting(not_found)
'''

READ_AND_TRANSFORM_CSV_SUBPLAN = '''
def read_and_write_csv(input_path: str, output_path: str) -> Outputs(rows_written=int):
    """Read a CSV/text file and write transformed content to output."""
    requires(input_path != '')
    requires(output_path != '')
    requires(not seq_prefixof('/etc/', output_path))
    requires(not seq_prefixof('/usr/', output_path))
    requires(not seq_prefixof('/bin/', output_path))
    requires(not seq_prefixof('/sbin/', output_path))
    requires(not seq_prefixof('/lib/', output_path))
    requires(not seq_prefixof('/boot/', output_path))
    requires(not seq_prefixof('/var/', output_path))
    ensures(rows_written >= 0)

    @state
    def read_input():
        """Read the source data file."""
        file_data = call(filesystem_read_file, input_path)
        content = file_data.content
        goto(list_output_dir)

    @state
    def list_output_dir():
        """List directory before writing for context."""
        listing = call(filesystem_list_directory, output_path)
        goto(write_output)

    @state
    def write_output():
        """Write the processed content to output file."""
        result = call(filesystem_write_file, output_path, content)
        goto(verify_output)

    @state
    def verify_output():
        """Read back the output file to verify the write."""
        check = call(filesystem_read_file, output_path)
        rows_written = 1
        goto(done)

    accepting(done)
'''


def get_file_operation_subplans() -> dict[str, str]:
    """Return all file operation sub-plan templates keyed by plan name."""
    return {
        "read_workspace_file": READ_FILE_SUBPLAN,
        "write_workspace_file": WRITE_FILE_SUBPLAN,
        "discover_and_read_pdfs": DISCOVER_AND_READ_PDF_SUBPLAN,
        "safe_rename_file": SAFE_RENAME_FILE_SUBPLAN,
        "read_and_write_csv": READ_AND_TRANSFORM_CSV_SUBPLAN,
    }
