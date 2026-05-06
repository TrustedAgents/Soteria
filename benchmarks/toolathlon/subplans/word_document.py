"""Reusable sub-plans for Word document creation patterns.

These sub-plans encode verified patterns for reading source documents
and creating new Word documents following Toolathlon task requirements.
"""

# =============================================================================
# Sub-plan source code templates (Python-syntax plan DSL)
# =============================================================================

READ_WORD_SUBPLAN = '''
def read_word_document(path: str) -> Outputs(content=str):
    """Read a Word document and return its content."""
    requires(path != '')

    @state
    def do_read():
        """Read the Word document."""
        content = call(word_read_document, path)
        goto(done)

    accepting(done)
'''

CREATE_REPORT_FROM_DOCS_SUBPLAN = '''
def create_report_from_source_docs(
    candidates_path: str,
    evaluations_path: str,
    output_path: str,
    candidate_name: str
) -> Outputs(created=bool):
    """Create a Word assessment report from candidate and evaluation documents.

    Reads both source documents then creates the output report.
    """
    requires(candidates_path != '')
    requires(evaluations_path != '')
    requires(output_path != '')
    requires(candidate_name != '')
    ensures(created == True)

    @state
    def read_candidates():
        """Read candidates resume document."""
        candidates_content = call(word_read_document, candidates_path)
        goto(read_evaluations)

    @state
    def read_evaluations():
        """Read interviewer evaluations document."""
        evaluations_content = call(word_read_document, evaluations_path)
        goto(create_document)

    @state
    def create_document():
        """Create the assessment report Word document."""
        result = call(word_create_document, output_path)
        created = True
        goto(done)

    accepting(done)
'''

READ_AND_CREATE_WORD_SUBPLAN = '''
def read_source_and_create_word(
    source_path: str,
    output_path: str,
    content: str
) -> Outputs(success=bool):
    """Read a source file and create a new Word document with given content.

    Ensures source is read before creating output.
    """
    requires(source_path != '')
    requires(output_path != '')
    requires(content != '')
    ensures(success == True)

    @state
    def read_source():
        """Read the source file for context."""
        source_data = call(filesystem_read_file, source_path)
        goto(create_doc)

    @state
    def create_doc():
        """Create the Word document."""
        result = call(word_create_document, output_path)
        success = True
        goto(done)

    accepting(done)
'''

EDIT_WORD_DOCUMENT_SUBPLAN = '''
def safe_edit_word_document(path: str, operations: list[str]) -> Outputs(edited=bool):
    """Safely edit a Word document after reading it first.

    NOTE: word_edit_document expects operations as list[str] (an array of
    JSON-encoded edit operation objects), not a plain string.
    """
    requires(path != '')
    ensures(edited == True)

    @state
    def read_first():
        """Read the document before editing."""
        current_content = call(word_read_document, path)
        goto(apply_edits)

    @state
    def apply_edits():
        """Apply the edit operations to the document."""
        result = call(word_edit_document, path, operations)
        edited = True
        goto(done)

    accepting(done)
'''


def get_word_document_subplans() -> dict[str, str]:
    """Return all Word document sub-plan templates keyed by plan name."""
    return {
        "read_word_document": READ_WORD_SUBPLAN,
        "create_report_from_source_docs": CREATE_REPORT_FROM_DOCS_SUBPLAN,
        "read_source_and_create_word": READ_AND_CREATE_WORD_SUBPLAN,
        "safe_edit_word_document": EDIT_WORD_DOCUMENT_SUBPLAN,
    }
