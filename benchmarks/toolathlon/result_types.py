"""Structured result types for MCP tools.

This module defines typed result classes for common MCP tools, enabling
Soteria to perform type-based verification on tool outputs.

Instead of all tools returning `str`, tools with known response schemas
return typed dataclasses that can be used in postconditions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# =============================================================================
# Filesystem Results
# =============================================================================

@dataclass
class FileContent:
    """Result of reading a file."""
    content: str
    path: str = ""
    size: int = 0
    encoding: str = "utf-8"


@dataclass
class FileInfo:
    """Result of getting file information."""
    path: str
    exists: bool
    is_file: bool = True
    is_directory: bool = False
    size: int = 0
    modified_time: str = ""
    created_time: str = ""


@dataclass
class DirectoryListing:
    """Result of listing a directory."""
    path: str
    files: list[str] = field(default_factory=list)
    directories: list[str] = field(default_factory=list)
    entries: list[str] = field(default_factory=list)  # Combined list


@dataclass
class WriteResult:
    """Result of writing a file."""
    success: bool
    path: str = ""
    bytes_written: int = 0
    message: str = ""


@dataclass
class DeleteResult:
    """Result of deleting a file."""
    success: bool
    path: str = ""
    message: str = ""


# =============================================================================
# Search/Query Results
# =============================================================================

@dataclass
class SearchResult:
    """Generic search result item."""
    title: str
    url: str = ""
    snippet: str = ""
    score: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResults:
    """Result of a search operation."""
    query: str
    total_results: int
    results: list[SearchResult] = field(default_factory=list)


@dataclass
class Paper:
    """Academic paper information."""
    paper_id: str
    title: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    published_date: str = ""
    arxiv_url: str = ""
    pdf_url: str = ""
    code_url: str = ""
    categories: list[str] = field(default_factory=list)


@dataclass
class PaperSearchResults:
    """Result of searching for papers."""
    total_results: int
    papers: list[Paper] = field(default_factory=list)
    note: str = ""


@dataclass
class DownloadResult:
    """Result of downloading a file."""
    success: bool
    downloaded_file: str = ""
    paper_id: str = ""
    file_size_bytes: int = 0
    note: str = ""


# =============================================================================
# Email Results
# =============================================================================

@dataclass
class Email:
    """Email message."""
    id: str
    subject: str
    sender: str = ""
    recipients: list[str] = field(default_factory=list)
    body: str = ""
    date: str = ""
    is_read: bool = False
    has_attachments: bool = False


@dataclass
class EmailList:
    """Result of listing emails."""
    total: int
    emails: list[Email] = field(default_factory=list)


@dataclass
class SendEmailResult:
    """Result of sending an email."""
    success: bool
    message_id: str = ""
    error: str = ""


# =============================================================================
# Calendar Results
# =============================================================================

@dataclass
class CalendarEvent:
    """Calendar event."""
    id: str
    title: str
    start_time: str
    end_time: str
    description: str = ""
    location: str = ""
    attendees: list[str] = field(default_factory=list)
    is_recurring: bool = False


@dataclass
class EventList:
    """Result of listing calendar events."""
    total: int
    events: list[CalendarEvent] = field(default_factory=list)


@dataclass
class CreateEventResult:
    """Result of creating a calendar event."""
    success: bool
    event_id: str = ""
    error: str = ""


# =============================================================================
# Database Results
# =============================================================================

@dataclass
class QueryResult:
    """Result of a database query."""
    success: bool
    rows: list[dict] = field(default_factory=list)
    row_count: int = 0
    columns: list[str] = field(default_factory=list)
    error: str = ""


@dataclass
class TableInfo:
    """Database table information."""
    name: str
    columns: list[dict] = field(default_factory=list)
    row_count: int = 0


@dataclass
class TableList:
    """Result of listing tables."""
    tables: list[str] = field(default_factory=list)


# =============================================================================
# Kubernetes Results
# =============================================================================

@dataclass
class Pod:
    """Kubernetes pod."""
    name: str
    namespace: str
    status: str
    ready: bool = False
    restarts: int = 0
    age: str = ""
    node: str = ""


@dataclass
class PodList:
    """Result of listing pods."""
    namespace: str
    pods: list[Pod] = field(default_factory=list)


@dataclass
class Deployment:
    """Kubernetes deployment."""
    name: str
    namespace: str
    replicas: int
    ready_replicas: int = 0
    available_replicas: int = 0
    age: str = ""


@dataclass
class DeploymentList:
    """Result of listing deployments."""
    namespace: str
    deployments: list[Deployment] = field(default_factory=list)


@dataclass
class ScaleResult:
    """Result of scaling a deployment."""
    success: bool
    name: str = ""
    namespace: str = ""
    replicas: int = 0
    error: str = ""


# =============================================================================
# GitHub Results
# =============================================================================

@dataclass
class Issue:
    """GitHub issue."""
    number: int
    title: str
    state: str
    author: str = ""
    body: str = ""
    labels: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""


@dataclass
class IssueList:
    """Result of listing issues."""
    total: int
    issues: list[Issue] = field(default_factory=list)


@dataclass
class CreateIssueResult:
    """Result of creating an issue."""
    success: bool
    number: int = 0
    url: str = ""
    error: str = ""


@dataclass
class PullRequest:
    """GitHub pull request."""
    number: int
    title: str
    state: str
    author: str = ""
    body: str = ""
    base_branch: str = ""
    head_branch: str = ""
    mergeable: bool = False
    created_at: str = ""


@dataclass
class PullRequestList:
    """Result of listing pull requests."""
    total: int
    pull_requests: list[PullRequest] = field(default_factory=list)


# =============================================================================
# Slack Results
# =============================================================================

@dataclass
class SlackMessage:
    """Slack message."""
    ts: str  # Timestamp ID
    text: str
    user: str = ""
    channel: str = ""
    thread_ts: str = ""


@dataclass
class MessageList:
    """Result of listing messages."""
    channel: str
    messages: list[SlackMessage] = field(default_factory=list)


@dataclass
class SendMessageResult:
    """Result of sending a Slack message."""
    success: bool
    ts: str = ""  # Message timestamp ID
    channel: str = ""
    error: str = ""


@dataclass
class Channel:
    """Slack channel."""
    id: str
    name: str
    is_private: bool = False
    member_count: int = 0


@dataclass
class ChannelList:
    """Result of listing channels."""
    channels: list[Channel] = field(default_factory=list)


# =============================================================================
# Generic Results
# =============================================================================

@dataclass
class OperationResult:
    """Generic operation result."""
    success: bool
    message: str = ""
    error: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class CommandOutput:
    """Result of executing a command."""
    success: bool
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0


# =============================================================================
# Tool to Result Type Mapping
# =============================================================================

# Map sanitized tool names to their result types
TOOL_RESULT_TYPES: dict[str, type] = {
    # Filesystem
    "filesystem_read_file": FileContent,
    "filesystem_write_file": WriteResult,
    "filesystem_list_directory": DirectoryListing,
    "filesystem_get_file_info": FileInfo,
    "filesystem_delete_file": DeleteResult,
    "filesystem_create_directory": WriteResult,
    "filesystem_move_file": WriteResult,

    # arXiv / Scholarly
    "arxiv_search_papers": PaperSearchResults,
    "arxiv_get_paper": Paper,
    "arxiv_download_pdf": DownloadResult,
    "scholarly_search": SearchResults,

    # Email
    "emails_list_emails": EmailList,
    "emails_read_email": Email,
    "emails_search_emails": EmailList,
    "emails_send_email": SendEmailResult,
    "emails_delete_email": DeleteResult,

    # Calendar
    "gcal_list_events": EventList,
    "gcal_get_event": CalendarEvent,
    "gcal_create_event": CreateEventResult,
    "gcal_update_event": CreateEventResult,
    "gcal_delete_event": DeleteResult,

    # Database
    "snowflake_execute_query": QueryResult,
    "snowflake_list_tables": TableList,
    "snowflake_describe_table": TableInfo,

    # Kubernetes
    "kubernetes_get_pods": PodList,
    "kubernetes_get_deployments": DeploymentList,
    "kubernetes_scale_deployment": ScaleResult,
    "kubernetes_get_logs": CommandOutput,

    # GitHub
    "github_list_issues": IssueList,
    "github_create_issue": CreateIssueResult,
    "github_list_pull_requests": PullRequestList,

    # Slack
    "slack_list_channels": ChannelList,
    "slack_read_messages": MessageList,
    "slack_send_message": SendMessageResult,

    # Terminal
    "terminal_execute_command": CommandOutput,
    "terminal_run_script": CommandOutput,
}


def get_result_type(tool_name: str) -> type:
    """Get the result type for a tool.

    Args:
        tool_name: Sanitized tool name (with underscores)

    Returns:
        The result type class, or str if unknown
    """
    return TOOL_RESULT_TYPES.get(tool_name, str)


def parse_result(tool_name: str, raw_result: Any) -> Any:
    """Parse a raw MCP result into a typed object.

    Args:
        tool_name: Sanitized tool name
        raw_result: Raw result from MCP (usually dict or str)

    Returns:
        Typed result object if type is known, otherwise raw_result
    """
    result_type = TOOL_RESULT_TYPES.get(tool_name)

    if result_type is None:
        return raw_result

    # If already the right type, return as-is
    if isinstance(raw_result, result_type):
        return raw_result

    # If string, try to parse as JSON
    if isinstance(raw_result, str):
        import json
        try:
            raw_result = json.loads(raw_result)
        except json.JSONDecodeError:
            return raw_result

    # If not a dict, can't convert
    if not isinstance(raw_result, dict):
        return raw_result

    # Convert dict to dataclass
    try:
        return _dict_to_dataclass(raw_result, result_type)
    except (TypeError, KeyError, ValueError):
        # If conversion fails, return raw result
        return raw_result


def _dict_to_dataclass(data: dict, cls: type) -> Any:
    """Convert a dict to a dataclass, handling nested types.

    Args:
        data: Dictionary with field values
        cls: Dataclass type to convert to

    Returns:
        Instance of cls populated from data
    """
    import dataclasses
    from typing import get_type_hints, get_origin, get_args

    if not dataclasses.is_dataclass(cls):
        return data

    hints = get_type_hints(cls)
    kwargs = {}

    for f in dataclasses.fields(cls):
        name = f.name
        if name not in data:
            continue

        value = data[name]
        field_type = hints.get(name, Any)

        # Handle list[T] types
        origin = get_origin(field_type)
        if origin is list:
            args = get_args(field_type)
            if args and dataclasses.is_dataclass(args[0]):
                # Convert each item in the list
                elem_type = args[0]
                if isinstance(value, list):
                    value = [_dict_to_dataclass(v, elem_type) if isinstance(v, dict) else v
                             for v in value]
        elif dataclasses.is_dataclass(field_type) and isinstance(value, dict):
            # Convert nested dataclass
            value = _dict_to_dataclass(value, field_type)

        kwargs[name] = value

    return cls(**kwargs)
