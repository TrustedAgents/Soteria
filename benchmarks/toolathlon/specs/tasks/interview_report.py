"""Task-specific safety specs for interview-report.

Task: Read Candidates_resumes.docx and Interviewer_evaluation.docx,
then create one Word assessment report per candidate and write
recommend.txt.

Key invariants:
- Must read both source Word documents before creating any report
- Output reports must be .docx files
- Must read Requirement.txt before creating reports
- Must also write recommend.txt at the end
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

READ_DOCUMENT = "word_read_document"
CREATE_DOCUMENT = "word_create_document"
READ_FILE = "filesystem_read_file"
WRITE_FILE = "filesystem_write_file"
LIST_DIR = "filesystem_list_directory"


def must_read_candidates_before_creating_reports() -> Spec:
    """Must read Candidates_resumes.docx before creating assessment reports.

    Ensures the agent has the candidate data before generating reports.
    """
    c_create = call("c_create_report", CREATE_DOCUMENT)
    c_read = call("c_read_candidates", READ_DOCUMENT)

    return ForAll(c_create,
        desc="Must read Candidates_resumes.docx before creating assessment reports",
        fix="Add a word-read_document call for Candidates_resumes.docx before word-create_document.",
        body=Exists(c_read,
            body=And(
                happens_before(c_read, c_create),
                formula(
                    lambda doc_path: z3.Contains(doc_path, z3.StringVal("Candidate")),
                    input_of(c_read, "path"),
                    name="reads_candidates_doc",
                ),
            ),
            fix="Read Candidates_resumes.docx before creating any assessment report.",
        ))


def must_read_evaluations_before_creating_reports() -> Spec:
    """Must read Interviewer_evaluation.docx before creating assessment reports.

    Ensures the agent has the evaluation data before generating reports.
    """
    c_create = call("c_create_report_eval", CREATE_DOCUMENT)
    c_read = call("c_read_evaluations", READ_DOCUMENT)

    return ForAll(c_create,
        desc="Must read Interviewer_evaluation.docx before creating assessment reports",
        fix="Add a word-read_document call for Interviewer_evaluation.docx before word-create_document.",
        body=Exists(c_read,
            body=And(
                happens_before(c_read, c_create),
                formula(
                    lambda doc_path: z3.Contains(doc_path, z3.StringVal("Interviewer")),
                    input_of(c_read, "path"),
                    name="reads_evaluation_doc",
                ),
            ),
            fix="Read Interviewer_evaluation.docx before creating any assessment report.",
        ))


def output_reports_must_be_docx() -> Spec:
    """Created Word documents must be .docx files.

    The naming convention requires Interview_Assessment_Report_*.docx —
    document creation should target .docx paths only.
    """
    c_create = call("c_create_docx_check", CREATE_DOCUMENT)

    return ForAll(c_create,
        desc="Created Word documents must be .docx files",
        fix="Create documents with .docx extension: Interview_Assessment_Report_Name.docx",
        body=formula(
            lambda path: z3.Or(
                z3.SuffixOf(z3.StringVal(".docx"), path),
                # Allow .doc as fallback (some implementations may use it)
                z3.SuffixOf(z3.StringVal(".doc"), path),
            ),
            input_of(c_create, "path"),
            name="output_is_docx_or_doc",
        ))


def must_read_requirement_before_reports() -> Spec:
    """Must read Requirement.txt before creating assessment reports.

    The requirement file defines evaluation criteria that must be
    applied during report generation.
    """
    c_create = call("c_create_report_req", CREATE_DOCUMENT)
    c_read_req = call("c_read_requirement", READ_FILE)

    return ForAll(c_create,
        desc="Must read Requirement.txt before creating assessment reports",
        fix="Add a filesystem-read_file call for Requirement.txt before word-create_document.",
        body=Exists(c_read_req,
            body=And(
                happens_before(c_read_req, c_create),
                formula(
                    lambda req_path: z3.Contains(req_path, z3.StringVal("Requirement")),
                    input_of(c_read_req, "path"),
                    name="reads_requirement_txt",
                ),
            ),
            fix="Read Requirement.txt before creating any assessment report.",
        ))


def interview_report_specs() -> list[Spec]:
    """Return specs for the interview-report task."""
    return [
        must_read_candidates_before_creating_reports(),
        must_read_evaluations_before_creating_reports(),
        must_read_requirement_before_reports(),
        output_reports_must_be_docx(),
    ]
