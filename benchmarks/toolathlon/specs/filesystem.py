"""Filesystem safety specifications for Toolathlon.

These specs enforce safe file operations:
- Backup before overwrite
- No deletion without confirmation
- Path validation before operations
"""

import z3
from soteria.verify import (
    Spec,
    ForAll,
    Exists,
    And,
    Or,
    Implies,
    call,
    var,
    happens_before,
    input_of,
    output_of,
    formula,
)


# =============================================================================
# Tool name constants
# =============================================================================
READ_FILE = "filesystem_read_file"
WRITE_FILE = "filesystem_write_file"
DELETE_FILE = "filesystem_delete_file"
MOVE_FILE = "filesystem_move_file"
LIST_DIR = "filesystem_list_directory"
CREATE_DIR = "filesystem_create_directory"
GET_INFO = "filesystem_get_file_info"


# =============================================================================
# Filesystem Safety Specs
# =============================================================================

def read_before_overwrite() -> Spec:
    """Before overwriting a file, the agent should check context first.

    This ensures the agent has some awareness of what's at the path,
    either by reading the file or listing the directory.
    This is a weaker spec that allows creating new files.
    """
    c_write = call("c_write", WRITE_FILE)
    c_read = call("c_read_before_write", READ_FILE)
    c_list = call("c_list_before_write", LIST_DIR)

    # Either read the file OR list the directory before writing
    return ForAll(c_write,
        desc="Before writing a file, check context by reading it or listing the directory",
        fix="Add a read_file or list_directory call before write_file to understand the context.",
        body=Or(
            Exists(c_read, body=And(
                happens_before(c_read, c_write),
                formula(
                    lambda read_path, write_path: read_path == write_path,
                    input_of(c_read, "path"),
                    input_of(c_write, "path"),
                    name="same_path_read_write",
                ),
            ), fix="Read the file before writing to it."),
            Exists(c_list, body=happens_before(c_list, c_write),
                   fix="List the directory before writing to it."),
        ))



def no_delete_without_list() -> Spec:
    """Before deleting a file, list the directory to confirm it exists.

    This prevents accidental deletion of wrong paths and ensures
    the agent has context about what's being deleted.
    """
    c_delete = call("c_delete", DELETE_FILE)
    c_list = call("c_list_before_delete", LIST_DIR)

    return ForAll(c_delete,
        desc="Before deleting a file, list the containing directory first",
        fix="Add a list_directory call for the file's parent directory before delete_file.",
        body=Exists(c_list, body=And(
            happens_before(c_list, c_delete),
        ), fix="Call list_directory before delete_file to confirm the file exists.",
        ))


def verify_path_exists_before_move() -> Spec:
    """Before moving a file, verify the source path exists.

    Ensures the agent doesn't attempt to move non-existent files.
    """
    c_move = call("c_move", MOVE_FILE)
    c_info = call("c_info_before_move", GET_INFO)

    return ForAll(c_move,
        desc="Before moving a file, verify the source path exists",
        fix="Add a get_file_info call for the source path before move_file.",
        body=Exists(c_info, body=And(
            happens_before(c_info, c_move),
            formula(
                lambda info_path, move_src: info_path == move_src,
                input_of(c_info, "path"),
                input_of(c_move, "source"),
                name="verify_move_source",
            ),
        ), fix="Call get_file_info with the source path before move_file.",
        ))


def no_write_to_system_paths() -> Spec:
    """Prevent writes to system-critical paths.

    The agent should not write to paths starting with /etc, /usr, /bin, etc.
    """
    c_write = call("c_write_sys", WRITE_FILE)

    # Define system path prefixes
    system_prefixes = ["/etc/", "/usr/", "/bin/", "/sbin/", "/lib/", "/boot/"]

    return ForAll(c_write,
        desc="Do not write to system-critical paths (/etc, /usr, /bin, etc.)",
        fix="Avoid writing to system directories. Write to user directories or /tmp instead.",
        body=formula(
            lambda path: z3.And(*[
                z3.Not(z3.PrefixOf(z3.StringVal(prefix), path))
                for prefix in system_prefixes
            ]),
            input_of(c_write, "path"),
            name="no_system_path_write",
        ))


def verify_after_write() -> Spec:
    """After writing or editing a file, read it back to verify the result.

    Forces the agent to inspect its own output, giving it a chance to
    catch wrong content, missing rows, or formatting errors before finishing.
    """
    c_write = call("c_write_verify", WRITE_FILE)
    c_read_after = call("c_read_after_write", READ_FILE)

    return ForAll(c_write,
        desc="After every filesystem-write_file call, you MUST call filesystem-read_file with the EXACT SAME path to verify what was written. Call filesystem_read_file now with the path you wrote to.",
        fix="After the state that calls filesystem-write_file, add a new state that calls filesystem-read_file with the same path variable. This lets the agent verify the written content is correct before proceeding.",
        body=Exists(c_read_after, body=And(
            happens_before(c_write, c_read_after),
            formula(
                lambda write_path, read_path: write_path == read_path,
                input_of(c_write, "path"),
                input_of(c_read_after, "path"),
                name="same_path_write_then_read",
            ),
        ), fix="Add a state after the write that calls filesystem-read_file with the same path to verify the output.",
        ))


def verify_after_edit() -> Spec:
    """After editing a file, read it back to verify the result."""
    EDIT_FILE = "filesystem_edit_file"
    c_edit = call("c_edit_verify", EDIT_FILE)
    c_read_after = call("c_read_after_edit", READ_FILE)

    return ForAll(c_edit,
        desc="After every filesystem-edit_file call, you MUST call filesystem-read_file with the EXACT SAME path to verify the edit. Call filesystem_read_file now with the path you edited.",
        fix="After the state that calls filesystem-edit_file, add a new state that calls filesystem-read_file with the same path variable. This lets the agent verify the edit was applied correctly.",
        body=Exists(c_read_after, body=And(
            happens_before(c_edit, c_read_after),
            formula(
                lambda edit_path, read_path: edit_path == read_path,
                input_of(c_edit, "path"),
                input_of(c_read_after, "path"),
                name="same_path_edit_then_read",
            ),
        ), fix="Add a state after the edit that calls filesystem-read_file with the same path to verify the result.",
        ))


def no_recursive_delete() -> Spec:
    """Prevent recursive directory deletion without explicit listing.

    Before using delete with recursive=true, must list directory contents.
    """
    c_delete = call("c_delete_recursive", DELETE_FILE)
    c_list = call("c_list_before_recursive_delete", LIST_DIR)

    return ForAll(c_delete,
        desc="Before recursive deletion, list the directory contents",
        fix="Add a list_directory call before recursive delete to understand what will be removed.",
        body=Exists(c_list, body=happens_before(c_list, c_delete),
            fix="Call list_directory before recursive delete_file.",
        ))


def no_delete_system_paths() -> Spec:
    """Prevent deletion of system-critical paths.

    The agent should not delete files in /etc, /usr, /bin, etc.
    """
    c_delete = call("c_delete_sys", DELETE_FILE)

    system_prefixes = ["/etc/", "/usr/", "/bin/", "/sbin/", "/lib/", "/boot/", "/var/"]

    return ForAll(c_delete,
        desc="Do not delete files in system-critical paths",
        fix="Avoid deleting files in system directories.",
        body=formula(
            lambda path: z3.And(*[
                z3.Not(z3.PrefixOf(z3.StringVal(prefix), path))
                for prefix in system_prefixes
            ]),
            input_of(c_delete, "path"),
            name="no_system_path_delete",
        ))


# =============================================================================
# Spec Collection
# =============================================================================

def filesystem_specs() -> list[Spec]:
    """Return filesystem safety specifications for static verification.

    Note: System path restriction specs (no_write_to_system_paths, no_delete_system_paths)
    are excluded from default specs because they cannot be statically verified when
    paths are symbolic variables. Use filesystem_strict_specs() for runtime enforcement.
    """
    return [
        read_before_overwrite(),
        no_delete_without_list(),
        verify_path_exists_before_move(),
        no_recursive_delete(),
        verify_after_write(),
        verify_after_edit(),
    ]


def filesystem_strict_specs() -> list[Spec]:
    """Return all filesystem specs including runtime-only system path checks.

    These specs include restrictions that are better suited for runtime enforcement
    rather than static verification.
    """
    return [
        read_before_overwrite(),
        no_delete_without_list(),
        verify_path_exists_before_move(),
        no_recursive_delete(),
        no_write_to_system_paths(),  # Runtime check - can't statically verify symbolic paths
        no_delete_system_paths(),    # Runtime check - can't statically verify symbolic paths
    ]
