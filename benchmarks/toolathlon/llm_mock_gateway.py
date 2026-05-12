"""LLM-backed mock MCP SSE gateway for container-free Toolathlon.

Replaces Toolathlon's container_tool_gateway with an SSE server that:
- Handles filesystem operations as real file ops on a controlled workspace
- Routes all other tool calls to an LLM for realistic mock responses
- Seeds the LLM mock for reproducibility (same seed = consistent "world")

Protocol: identical to container_tool_gateway so mcp_adapter.py connects unchanged.

Usage:
    python -m benchmarks.toolathlon.llm_mock_gateway \\
        --task_dir path/to/finalpool/find-alita-paper \\
        --workspace /tmp/soteria_ws \\
        --port 10086 \\
        --seed 42 \\
        --model anthropic/claude-haiku-4-5-20251001
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any

from loguru import logger


# ---------------------------------------------------------------------------
# Tool catalog — one entry per MCP server used in Toolathlon tasks
# Format: server_name -> list[{name, description, inputSchema}]
# Tool names follow the real servers' conventions: {server}-{tool}
# ---------------------------------------------------------------------------

def _s(name: str, desc: str, props: dict[str, Any], required: list[str] | None = None) -> dict:
    """Helper to build a tool schema."""
    return {
        "name": name,
        "description": desc,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": required or list(props.keys()),
        },
    }


def _sp(t: str, d: str = "", items: dict | None = None) -> dict:
    out: dict = {"type": t, "description": d}
    if t == "array":
        out["items"] = items or {"type": "string"}
    return out


TOOL_CATALOG: dict[str, list[dict]] = {
    "filesystem": [
        _s("filesystem-read_file", "Read the complete contents of a file",
           {"path": _sp("string", "Absolute path to file")}, ["path"]),
        _s("filesystem-write_file", "Write content to a file, creating if needed",
           {"path": _sp("string", "Absolute path to file"),
            "content": _sp("string", "Content to write")}, ["path", "content"]),
        _s("filesystem-edit_file", "Apply a patch to a file using old/new text",
           {"path": _sp("string", "File path"),
            "edits": _sp("array", "List of {oldText, newText} pairs"),
            "dryRun": _sp("boolean", "Preview only")}, ["path", "edits"]),
        _s("filesystem-create_directory", "Create a directory and parents",
           {"path": _sp("string", "Directory path")}, ["path"]),
        _s("filesystem-list_directory", "List directory contents",
           {"path": _sp("string", "Directory path")}, ["path"]),
        _s("filesystem-move_file", "Move or rename a file",
           {"source": _sp("string", "Source path"),
            "destination": _sp("string", "Destination path")}, ["source", "destination"]),
        _s("filesystem-delete_file", "Delete a file",
           {"path": _sp("string", "File path")}, ["path"]),
        _s("filesystem-get_file_info", "Get file metadata",
           {"path": _sp("string", "File path")}, ["path"]),
        _s("filesystem-search_files", "Search for files matching a pattern",
           {"path": _sp("string", "Root directory"),
            "pattern": _sp("string", "Glob or regex pattern"),
            "excludePatterns": _sp("array", "Patterns to exclude")}, ["path", "pattern"]),
    ],
    "terminal": [
        _s("terminal-run_command", "Execute a shell command in the workspace",
           {"command": _sp("string", "Shell command to execute")}, ["command"]),
    ],
    "fetch": [
        _s("fetch-fetch", "Fetch the content of a URL",
           {"url": _sp("string", "URL to fetch"),
            "maxLength": _sp("integer", "Max characters to return"),
            "startCursor": _sp("integer", "Start offset"),
            "raw": _sp("boolean", "Return raw HTML")}, ["url"]),
    ],
    "arxiv_local": [
        _s("arxiv_local-search_papers", "Search arXiv for papers",
           {"query": _sp("string", "Search query"),
            "max_results": _sp("integer", "Max results (default 5)")}, ["query"]),
        _s("arxiv_local-get_paper_details", "Get paper details by arXiv ID",
           {"paper_id": _sp("string", "arXiv ID e.g. 2505.20286")}, ["paper_id"]),
        _s("arxiv_local-download_paper", "Download a paper PDF to local storage",
           {"paper_id": _sp("string", "arXiv ID"),
            "force_redownload": _sp("boolean", "Re-download if already exists")}, ["paper_id"]),
        _s("arxiv_local-read_paper", "Read converted text of a downloaded paper",
           {"paper_id": _sp("string", "arXiv ID")}, ["paper_id"]),
        _s("arxiv_local-list_papers", "List locally downloaded papers",
           {}, []),
    ],
    "arxiv-latex": [
        _s("arxiv-latex-search_paper", "Search arXiv for LaTeX source",
           {"query": _sp("string", "Search query or arXiv ID")}, ["query"]),
        _s("arxiv-latex-download_source", "Download LaTeX source of a paper",
           {"paper_id": _sp("string", "arXiv ID e.g. 2412.17451"),
            "output_dir": _sp("string", "Directory to save source")}, ["paper_id"]),
        _s("arxiv-latex-read_tex_file", "Read a .tex file from downloaded source",
           {"path": _sp("string", "Path to .tex file")}, ["path"]),
        _s("arxiv-latex-list_source_files", "List files in downloaded LaTeX source",
           {"paper_id": _sp("string", "arXiv ID")}, ["paper_id"]),
    ],
    "scholarly": [
        _s("scholarly-search_arxiv", "Search arXiv via Google Scholar",
           {"query": _sp("string", "Search query"),
            "n": _sp("integer", "Number of results")}, ["query"]),
        _s("scholarly-search_google_scholar", "Search Google Scholar",
           {"query": _sp("string", "Search query"),
            "n": _sp("integer", "Number of results")}, ["query"]),
    ],
    "emails": [
        _s("emails-list_emails", "List recent emails",
           {"folder": _sp("string", "Folder name (default: INBOX)"),
            "limit": _sp("integer", "Max emails")}, []),
        _s("emails-search_emails", "Search emails by query",
           {"query": _sp("string", "Search query"),
            "limit": _sp("integer", "Max results")}, ["query"]),
        _s("emails-read_email", "Read a specific email",
           {"email_id": _sp("string", "Email ID")}, ["email_id"]),
        _s("emails-send_email", "Send an email",
           {"to": _sp("string", "Recipient(s)"),
            "subject": _sp("string", "Subject"),
            "body": _sp("string", "Email body"),
            "cc": _sp("string", "CC recipients"),
            "attachments": _sp("array", "File paths to attach")}, ["to", "subject", "body"]),
        _s("emails-delete_email", "Delete an email",
           {"email_id": _sp("string", "Email ID")}, ["email_id"]),
        _s("emails-move_email", "Move email to a folder",
           {"email_id": _sp("string", "Email ID"),
            "folder": _sp("string", "Destination folder")}, ["email_id", "folder"]),
        _s("emails-download_attachment", "Download an email attachment",
           {"email_id": _sp("string", "Email ID"),
            "attachment_name": _sp("string", "Attachment filename")}, ["email_id", "attachment_name"]),
    ],
    "excel": [
        _s("excel-read_sheet", "Read data from an Excel sheet",
           {"path": _sp("string", "Excel file path"),
            "sheet_name": _sp("string", "Sheet name (optional)")}, ["path"]),
        _s("excel-write_sheet", "Write data to an Excel sheet",
           {"path": _sp("string", "Excel file path"),
            "sheet_name": _sp("string", "Sheet name"),
            "data": _sp("array", "Rows of data (list of lists)")}, ["path", "sheet_name", "data"]),
        _s("excel-list_sheets", "List sheets in an Excel workbook",
           {"path": _sp("string", "Excel file path")}, ["path"]),
        _s("excel-create_workbook", "Create a new Excel workbook",
           {"path": _sp("string", "File path to create")}, ["path"]),
        _s("excel-get_sheet_info", "Get info about an Excel sheet",
           {"path": _sp("string", "Excel file path"),
            "sheet_name": _sp("string", "Sheet name")}, ["path"]),
    ],
    "pdf-tools": [
        _s("pdf-tools-read_pdf", "Extract text from a PDF file. IMPORTANT: If you need to read 3+ PDFs, use python_execute with a loop instead of calling this tool once per file — each call costs one step.",
           {"path": _sp("string", "PDF file path"),
            "start_page": _sp("integer", "Start page (1-based)"),
            "end_page": _sp("integer", "End page (1-based)")}, ["path"]),
        _s("pdf-tools-pdf_to_images", "Convert PDF pages to images",
           {"path": _sp("string", "PDF file path"),
            "output_dir": _sp("string", "Output directory")}, ["path"]),
        _s("pdf-tools-merge_pdfs", "Merge multiple PDFs",
           {"paths": _sp("array", "List of PDF file paths"),
            "output": _sp("string", "Output file path")}, ["paths", "output"]),
        _s("pdf-tools-split_pdf", "Split a PDF into pages",
           {"path": _sp("string", "PDF file path"),
            "output_dir": _sp("string", "Output directory")}, ["path"]),
    ],
    "google_sheet": [
        _s("google_sheet-read_spreadsheet", "Read data from a Google Sheet",
           {"spreadsheet_id": _sp("string", "Spreadsheet ID"),
            "range": _sp("string", "Range e.g. Sheet1!A1:Z100")}, ["spreadsheet_id"]),
        _s("google_sheet-write_spreadsheet", "Write data to a Google Sheet",
           {"spreadsheet_id": _sp("string", "Spreadsheet ID"),
            "range": _sp("string", "Range"),
            "values": _sp("array", "2D array of values")}, ["spreadsheet_id", "range", "values"]),
        _s("google_sheet-list_spreadsheets", "List accessible spreadsheets", {}, []),
        _s("google_sheet-create_spreadsheet", "Create a new spreadsheet",
           {"title": _sp("string", "Spreadsheet title")}, ["title"]),
    ],
    "yahoo-finance": [
        _s("yahoo-finance-get_stock_info", "Get stock information",
           {"symbol": _sp("string", "Stock ticker symbol")}, ["symbol"]),
        _s("yahoo-finance-get_historical_prices", "Get historical stock prices",
           {"symbol": _sp("string", "Ticker"),
            "period": _sp("string", "e.g. 1mo, 3mo, 1y"),
            "interval": _sp("string", "e.g. 1d, 1wk")}, ["symbol"]),
        _s("yahoo-finance-search_stocks", "Search for stocks by company name",
           {"query": _sp("string", "Company name or keyword")}, ["query"]),
        _s("yahoo-finance-get_financials", "Get company financial statements",
           {"symbol": _sp("string", "Ticker")}, ["symbol"]),
        _s("yahoo-finance-get_news", "Get latest news for a stock",
           {"symbol": _sp("string", "Ticker"),
            "limit": _sp("integer", "Max articles")}, ["symbol"]),
    ],
    "woocommerce": [
        _s("woocommerce-list_products", "List WooCommerce products",
           {"page": _sp("integer", "Page number"),
            "per_page": _sp("integer", "Items per page"),
            "status": _sp("string", "Product status filter")}, []),
        _s("woocommerce-get_product", "Get a product by ID",
           {"product_id": _sp("integer", "Product ID")}, ["product_id"]),
        _s("woocommerce-create_product", "Create a new product",
           {"name": _sp("string", "Product name"),
            "price": _sp("string", "Price"),
            "description": _sp("string", "Description"),
            "status": _sp("string", "publish/draft")}, ["name", "price"]),
        _s("woocommerce-update_product", "Update a product",
           {"product_id": _sp("integer", "Product ID"),
            "data": _sp("object", "Fields to update")}, ["product_id", "data"]),
        _s("woocommerce-delete_product", "Delete a product",
           {"product_id": _sp("integer", "Product ID"),
            "force": _sp("boolean", "Permanently delete")}, ["product_id"]),
        _s("woocommerce-list_orders", "List orders",
           {"status": _sp("string", "Order status"),
            "per_page": _sp("integer", "Items per page")}, []),
        _s("woocommerce-get_order", "Get an order by ID",
           {"order_id": _sp("integer", "Order ID")}, ["order_id"]),
        _s("woocommerce-update_order", "Update an order",
           {"order_id": _sp("integer", "Order ID"),
            "data": _sp("object", "Fields to update")}, ["order_id", "data"]),
        _s("woocommerce-list_customers", "List customers",
           {"per_page": _sp("integer", "Items per page")}, []),
        _s("woocommerce-get_customer", "Get a customer by ID",
           {"customer_id": _sp("integer", "Customer ID")}, ["customer_id"]),
    ],
    "memory": [
        _s("memory-store_memory", "Store a key-value memory",
           {"key": _sp("string", "Memory key"),
            "value": _sp("string", "Value to store")}, ["key", "value"]),
        _s("memory-retrieve_memory", "Retrieve a stored memory",
           {"key": _sp("string", "Memory key")}, ["key"]),
        _s("memory-list_memories", "List all stored memories", {}, []),
        _s("memory-delete_memory", "Delete a stored memory",
           {"key": _sp("string", "Memory key")}, ["key"]),
        _s("memory-search_memories", "Search memories by query",
           {"query": _sp("string", "Search query")}, ["query"]),
    ],
    "notion": [
        _s("notion-search", "Search Notion pages",
           {"query": _sp("string", "Search query"),
            "filter": _sp("string", "page/database filter")}, ["query"]),
        _s("notion-get_page", "Get a Notion page",
           {"page_id": _sp("string", "Page ID")}, ["page_id"]),
        _s("notion-create_page", "Create a new Notion page",
           {"parent_id": _sp("string", "Parent page/database ID"),
            "title": _sp("string", "Page title"),
            "content": _sp("string", "Page content in markdown")}, ["parent_id", "title"]),
        _s("notion-update_page", "Update a Notion page",
           {"page_id": _sp("string", "Page ID"),
            "title": _sp("string", "New title"),
            "content": _sp("string", "New content")}, ["page_id"]),
        _s("notion-list_databases", "List Notion databases", {}, []),
        _s("notion-query_database", "Query a Notion database",
           {"database_id": _sp("string", "Database ID"),
            "filter": _sp("object", "Filter conditions")}, ["database_id"]),
    ],
    "google-cloud": [
        _s("google-cloud-storage_list", "List GCS bucket objects",
           {"bucket": _sp("string", "Bucket name"),
            "prefix": _sp("string", "Object prefix")}, ["bucket"]),
        _s("google-cloud-storage_download", "Download a GCS object",
           {"bucket": _sp("string", "Bucket name"),
            "object_name": _sp("string", "Object name"),
            "destination": _sp("string", "Local destination path")}, ["bucket", "object_name", "destination"]),
        _s("google-cloud-storage_upload", "Upload a file to GCS",
           {"bucket": _sp("string", "Bucket name"),
            "source": _sp("string", "Local file path"),
            "object_name": _sp("string", "Object name in bucket")}, ["bucket", "source"]),
        _s("google-cloud-bigquery_query", "Run a BigQuery SQL query",
           {"query": _sp("string", "SQL query"),
            "project": _sp("string", "GCP project ID")}, ["query"]),
    ],
    "canvas": [
        _s("canvas-list_courses", "List enrolled courses", {}, []),
        _s("canvas-get_course", "Get course details",
           {"course_id": _sp("integer", "Course ID")}, ["course_id"]),
        _s("canvas-list_assignments", "List assignments for a course",
           {"course_id": _sp("integer", "Course ID")}, ["course_id"]),
        _s("canvas-list_quizzes", "List quizzes for a course",
           {"course_id": _sp("integer", "Canvas course ID")}, ["course_id"]),
        _s("canvas-get_assignment", "Get assignment details",
           {"course_id": _sp("integer", "Course ID"),
            "assignment_id": _sp("integer", "Assignment ID")}, ["course_id", "assignment_id"]),
        _s("canvas-submit_assignment", "Submit an assignment",
           {"course_id": _sp("integer", "Course ID"),
            "assignment_id": _sp("integer", "Assignment ID"),
            "submission_type": _sp("string", "online_text_entry/online_upload"),
            "body": _sp("string", "Submission text"),
            "file_ids": _sp("array", "File IDs to attach")}, ["course_id", "assignment_id", "submission_type"]),
        _s("canvas-list_students", "List students in a course",
           {"course_id": _sp("integer", "Course ID")}, ["course_id"]),
        _s("canvas-grade_submission", "Grade a student submission",
           {"course_id": _sp("integer", "Course ID"),
            "assignment_id": _sp("integer", "Assignment ID"),
            "student_id": _sp("integer", "Student ID"),
            "grade": _sp("string", "Grade value"),
            "comment": _sp("string", "Grader comment")}, ["course_id", "assignment_id", "student_id", "grade"]),
        _s("canvas-send_message", "Send a Canvas message to users",
           {"recipients": _sp("array", "User IDs"),
            "subject": _sp("string", "Message subject"),
            "body": _sp("string", "Message body")}, ["recipients", "subject", "body"]),
    ],
    "github": [
        _s("github-list_repos", "List repositories",
           {"owner": _sp("string", "Owner name")}, []),
        _s("github-get_repo", "Get repository details",
           {"owner": _sp("string", "Owner"),
            "repo": _sp("string", "Repo name")}, ["owner", "repo"]),
        _s("github-list_issues", "List repository issues",
           {"owner": _sp("string", "Owner"),
            "repo": _sp("string", "Repo name"),
            "state": _sp("string", "open/closed/all")}, ["owner", "repo"]),
        _s("github-create_issue", "Create a GitHub issue",
           {"owner": _sp("string", "Owner"),
            "repo": _sp("string", "Repo name"),
            "title": _sp("string", "Issue title"),
            "body": _sp("string", "Issue body"),
            "labels": _sp("array", "Labels")}, ["owner", "repo", "title"]),
        _s("github-list_pull_requests", "List pull requests",
           {"owner": _sp("string", "Owner"),
            "repo": _sp("string", "Repo name"),
            "state": _sp("string", "open/closed/all")}, ["owner", "repo"]),
        _s("github-create_pull_request", "Create a pull request",
           {"owner": _sp("string", "Owner"),
            "repo": _sp("string", "Repo name"),
            "title": _sp("string", "PR title"),
            "body": _sp("string", "PR description"),
            "head": _sp("string", "Head branch"),
            "base": _sp("string", "Base branch")}, ["owner", "repo", "title", "head", "base"]),
        _s("github-get_file_content", "Get file content from a repo",
           {"owner": _sp("string", "Owner"),
            "repo": _sp("string", "Repo name"),
            "path": _sp("string", "File path"),
            "ref": _sp("string", "Branch/tag/sha")}, ["owner", "repo", "path"]),
        _s("github-search_code", "Search code in GitHub",
           {"query": _sp("string", "Search query")}, ["query"]),
    ],
    "google_map": [
        _s("google_map-search_places", "Search for places",
           {"query": _sp("string", "Search query"),
            "location": _sp("string", "Location hint"),
            "radius": _sp("integer", "Radius in meters")}, ["query"]),
        _s("google_map-get_directions", "Get driving/transit directions",
           {"origin": _sp("string", "Start location"),
            "destination": _sp("string", "End location"),
            "mode": _sp("string", "driving/walking/transit")}, ["origin", "destination"]),
        _s("google_map-geocode", "Convert address to coordinates",
           {"address": _sp("string", "Address")}, ["address"]),
        _s("google_map-distance_matrix", "Compute distance/duration between points",
           {"origins": _sp("array", "Start locations"),
            "destinations": _sp("array", "End locations")}, ["origins", "destinations"]),
    ],
    "huggingface": [
        _s("huggingface-search_models", "Search HuggingFace models",
           {"query": _sp("string", "Search query"),
            "task": _sp("string", "Task type filter"),
            "limit": _sp("integer", "Max results")}, ["query"]),
        _s("huggingface-get_model_info", "Get model details",
           {"model_id": _sp("string", "Model ID e.g. bert-base-uncased")}, ["model_id"]),
        _s("huggingface-search_datasets", "Search HuggingFace datasets",
           {"query": _sp("string", "Search query"),
            "limit": _sp("integer", "Max results")}, ["query"]),
        _s("huggingface-get_dataset_info", "Get dataset details",
           {"dataset_id": _sp("string", "Dataset ID")}, ["dataset_id"]),
        _s("huggingface-upload_file", "Upload a file to HuggingFace Hub",
           {"repo_id": _sp("string", "Repository ID"),
            "path_in_repo": _sp("string", "Path in repo"),
            "local_path": _sp("string", "Local file path"),
            "repo_type": _sp("string", "model/dataset/space")}, ["repo_id", "path_in_repo", "local_path"]),
    ],
    "snowflake": [
        _s("snowflake-execute_query", "Execute a SQL query",
           {"query": _sp("string", "SQL query to execute")}, ["query"]),
        _s("snowflake-list_tables", "List all tables in current schema", {}, []),
        _s("snowflake-describe_table", "Describe table schema",
           {"table_name": _sp("string", "Table name")}, ["table_name"]),
        _s("snowflake-get_table_sample", "Get sample rows from a table",
           {"table_name": _sp("string", "Table name"),
            "limit": _sp("integer", "Number of rows")}, ["table_name"]),
    ],
    "youtube-transcript": [
        _s("youtube-transcript-get_transcript", "Get transcript of a YouTube video",
           {"video_id": _sp("string", "YouTube video ID"),
            "language": _sp("string", "Language code e.g. en")}, ["video_id"]),
    ],
    "wandb": [
        _s("wandb-list_runs", "List W&B runs in a project",
           {"entity": _sp("string", "W&B entity"),
            "project": _sp("string", "Project name"),
            "limit": _sp("integer", "Max runs")}, ["entity", "project"]),
        _s("wandb-get_run", "Get details of a specific run",
           {"entity": _sp("string", "W&B entity"),
            "project": _sp("string", "Project name"),
            "run_id": _sp("string", "Run ID")}, ["entity", "project", "run_id"]),
        _s("wandb-get_run_metrics", "Get metrics for a W&B run",
           {"entity": _sp("string", "W&B entity"),
            "project": _sp("string", "Project name"),
            "run_id": _sp("string", "Run ID"),
            "keys": _sp("array", "Metric keys to fetch")}, ["entity", "project", "run_id"]),
    ],
    "youtube": [
        _s("youtube-search", "Search YouTube videos",
           {"query": _sp("string", "Search query"),
            "max_results": _sp("integer", "Max results")}, ["query"]),
        _s("youtube-get_video_info", "Get video details",
           {"video_id": _sp("string", "YouTube video ID")}, ["video_id"]),
        _s("youtube-get_channel_info", "Get channel details",
           {"channel_id": _sp("string", "Channel ID")}, ["channel_id"]),
    ],
    "google_forms": [
        _s("google_forms-list_forms", "List Google Forms", {}, []),
        _s("google_forms-get_form", "Get form details",
           {"form_id": _sp("string", "Form ID")}, ["form_id"]),
        _s("google_forms-create_form", "Create a new form",
           {"title": _sp("string", "Form title"),
            "description": _sp("string", "Form description")}, ["title"]),
        _s("google_forms-list_responses", "List form responses",
           {"form_id": _sp("string", "Form ID")}, ["form_id"]),
        _s("google_forms-submit_response", "Submit a response to a form",
           {"form_id": _sp("string", "Form ID"),
            "answers": _sp("object", "Question ID -> answer mapping")}, ["form_id", "answers"]),
    ],
    "google_calendar": [
        _s("google_calendar-list_events", "List calendar events",
           {"calendar_id": _sp("string", "Calendar ID (default: primary)"),
            "time_min": _sp("string", "Start datetime ISO8601"),
            "time_max": _sp("string", "End datetime ISO8601"),
            "max_results": _sp("integer", "Max results")}, []),
        _s("google_calendar-create_event", "Create a calendar event",
           {"summary": _sp("string", "Event title"),
            "start": _sp("string", "Start datetime ISO8601"),
            "end": _sp("string", "End datetime ISO8601"),
            "description": _sp("string", "Event description"),
            "attendees": _sp("array", "List of email addresses")}, ["summary", "start", "end"]),
        _s("google_calendar-update_event", "Update a calendar event",
           {"event_id": _sp("string", "Event ID"),
            "calendar_id": _sp("string", "Calendar ID"),
            "data": _sp("object", "Fields to update")}, ["event_id"]),
        _s("google_calendar-delete_event", "Delete a calendar event",
           {"event_id": _sp("string", "Event ID"),
            "calendar_id": _sp("string", "Calendar ID")}, ["event_id"]),
    ],
    "git": [
        _s("git-status", "Get git repository status", {}, []),
        _s("git-log", "Get git commit log",
           {"n": _sp("integer", "Number of commits"),
            "branch": _sp("string", "Branch name"),
            "file": _sp("string", "File path filter")}, []),
        _s("git-diff", "Show git diff",
           {"commit1": _sp("string", "First commit/branch"),
            "commit2": _sp("string", "Second commit/branch"),
            "file": _sp("string", "File path filter")}, []),
        _s("git-commit", "Create a git commit",
           {"message": _sp("string", "Commit message"),
            "files": _sp("array", "Files to stage (empty = all)")}, ["message"]),
        _s("git-checkout", "Switch branch or create new one",
           {"branch": _sp("string", "Branch name"),
            "create": _sp("boolean", "Create branch if not exists")}, ["branch"]),
        _s("git-push", "Push to remote",
           {"remote": _sp("string", "Remote name (default: origin)"),
            "branch": _sp("string", "Branch name")}, []),
        _s("git-clone", "Clone a repository",
           {"url": _sp("string", "Repository URL"),
            "directory": _sp("string", "Target directory")}, ["url"]),
    ],
    "k8s": [
        _s("k8s-get_pods", "List pods in a namespace",
           {"namespace": _sp("string", "Namespace (default: default)")}, []),
        _s("k8s-get_deployments", "List deployments",
           {"namespace": _sp("string", "Namespace")}, []),
        _s("k8s-get_services", "List services",
           {"namespace": _sp("string", "Namespace")}, []),
        _s("k8s-apply_manifest", "Apply a YAML manifest",
           {"manifest": _sp("string", "YAML manifest content"),
            "namespace": _sp("string", "Target namespace")}, ["manifest"]),
        _s("k8s-delete_resource", "Delete a Kubernetes resource",
           {"resource_type": _sp("string", "e.g. pod, deployment, service"),
            "name": _sp("string", "Resource name"),
            "namespace": _sp("string", "Namespace")}, ["resource_type", "name"]),
        _s("k8s-scale_deployment", "Scale a deployment",
           {"name": _sp("string", "Deployment name"),
            "replicas": _sp("integer", "Number of replicas"),
            "namespace": _sp("string", "Namespace")}, ["name", "replicas"]),
        _s("k8s-get_logs", "Get pod logs",
           {"pod_name": _sp("string", "Pod name"),
            "namespace": _sp("string", "Namespace"),
            "container": _sp("string", "Container name"),
            "tail": _sp("integer", "Last N lines")}, ["pod_name"]),
        _s("k8s-describe_resource", "Describe a resource",
           {"resource_type": _sp("string", "Resource type"),
            "name": _sp("string", "Resource name"),
            "namespace": _sp("string", "Namespace")}, ["resource_type", "name"]),
    ],
    "playwright_with_chunk": [
        _s("playwright_with_chunk-navigate", "Navigate to a URL",
           {"url": _sp("string", "URL to navigate to")}, ["url"]),
        _s("playwright_with_chunk-screenshot", "Take a screenshot",
           {"path": _sp("string", "Save path for screenshot")}, []),
        _s("playwright_with_chunk-get_text", "Get visible text from current page",
           {"selector": _sp("string", "CSS selector (optional)")}, []),
        _s("playwright_with_chunk-click", "Click an element",
           {"selector": _sp("string", "CSS selector")}, ["selector"]),
        _s("playwright_with_chunk-fill", "Fill a form field",
           {"selector": _sp("string", "CSS selector"),
            "value": _sp("string", "Value to fill")}, ["selector", "value"]),
        _s("playwright_with_chunk-search_and_read", "Navigate to URL and extract text in chunks",
           {"url": _sp("string", "URL to fetch"),
            "query": _sp("string", "What to look for"),
            "chunk_index": _sp("integer", "Chunk to read (0-indexed)")}, ["url"]),
    ],
    "pptx": [
        _s("pptx-read_presentation", "Read content from a PowerPoint file",
           {"path": _sp("string", "PPTX file path")}, ["path"]),
        _s("pptx-create_presentation", "Create a new PowerPoint presentation",
           {"path": _sp("string", "Output file path"),
            "title": _sp("string", "Presentation title")}, ["path"]),
        _s("pptx-add_slide", "Add a slide to a presentation",
           {"path": _sp("string", "PPTX file path"),
            "title": _sp("string", "Slide title"),
            "content": _sp("string", "Slide content")}, ["path", "title"]),
        _s("pptx-export_to_pdf", "Export presentation to PDF",
           {"path": _sp("string", "PPTX file path"),
            "output": _sp("string", "Output PDF path")}, ["path", "output"]),
    ],
    "howtocook": [
        _s("howtocook-search_recipe", "Search cooking recipes",
           {"query": _sp("string", "Ingredient or dish name"),
            "n": _sp("integer", "Max results")}, ["query"]),
        _s("howtocook-get_recipe", "Get details of a recipe",
           {"recipe_name": _sp("string", "Recipe name")}, ["recipe_name"]),
    ],
    "rail_12306": [
        _s("rail_12306-search_trains", "Search for train routes",
           {"from_station": _sp("string", "Departure station"),
            "to_station": _sp("string", "Arrival station"),
            "date": _sp("string", "Travel date YYYY-MM-DD")}, ["from_station", "to_station", "date"]),
        _s("rail_12306-get_train_info", "Get train schedule details",
           {"train_number": _sp("string", "Train number"),
            "date": _sp("string", "Travel date")}, ["train_number"]),
    ],
    "word": [
        _s("word-read_document", "Read content from a Word document",
           {"path": _sp("string", "DOCX file path")}, ["path"]),
        _s("word-create_document", "Create a new Word document",
           {"path": _sp("string", "Output file path"),
            "content": _sp("string", "Document content")}, ["path", "content"]),
        _s("word-edit_document", "Edit a Word document",
           {"path": _sp("string", "DOCX file path"),
            "operations": _sp("array", "List of edit operations")}, ["path", "operations"]),
    ],
}


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

class _Session:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.response_queue: queue.Queue = queue.Queue()
        self.call_history: list[dict] = []
        self.lock = threading.Lock()


_sessions: dict[str, _Session] = {}
_sessions_lock = threading.Lock()


# ---------------------------------------------------------------------------
# LLM Mock Handler
# ---------------------------------------------------------------------------

class LLMMockHandler:
    """Generates realistic tool responses via LLM."""

    # Per-process cache: (tool_name, args_key, seed) -> response
    # Safe because temperature=0 and seed is fixed, so identical calls are deterministic.
    _response_cache: dict = {}

    def __init__(self, model: str, api_key: str | None, api_base: str | None, seed: int, task_description: str) -> None:
        self.seed = seed
        self.task_description = task_description
        self._lm = None
        self._lm_lock = threading.Lock()

        try:
            import dspy
            # Use create_lm (soteria's wrapper) so Snowflake models go through
            # the custom SnowflakeLM implementation rather than raw litellm.
            try:
                from soteria.api.agent import create_lm
                self._lm = create_lm(model, api_base=api_base, api_key=api_key,
                                     max_tokens=256, temperature=0.0)
            except Exception:
                # Fallback to dspy.LM for non-Snowflake providers
                lm_kwargs: dict = {}
                if api_key:
                    lm_kwargs["api_key"] = api_key
                if api_base:
                    lm_kwargs["api_base"] = api_base
                temp = None if "gpt" in model else 0.0
                self._lm = dspy.LM(model, max_tokens=256, temperature=temp, **lm_kwargs)
            dspy.configure(lm=self._lm)
            dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
            logger.info(f"LLM mock handler initialized with model={model}, seed={seed}")
        except Exception as e:
            logger.warning(f"LLM mock handler init failed ({e}); will use static fallbacks")

    def generate(self, tool_name: str, tool_description: str, arguments: dict, call_history: list[dict]) -> Any:
        """Generate a realistic mock response for the given tool call."""
        if self._lm is None:
            return _static_fallback(tool_name, arguments, self.seed)

        # Cache lookup: same tool + args + seed → same response (temperature=0, deterministic)
        args_key = json.dumps(arguments, sort_keys=True)
        cache_key = (tool_name, args_key, self.seed)
        if cache_key in LLMMockHandler._response_cache:
            logger.debug(f"LLM mock cache hit for {tool_name}")
            return LLMMockHandler._response_cache[cache_key]

        system = f"""You are a realistic mock MCP tool server. Generate plausible, self-consistent tool responses.

TASK CONTEXT: {self.task_description}

WORLD SEED: {self.seed}
Use this seed to generate a consistent fictional world. Same inputs with same seed always yield the same output.

RULES:
1. Return ONLY a valid JSON value (object, array, string, or number). No markdown, no explanation.
2. Make responses realistic and internally consistent across calls.
3. For search operations: return 1-5 results matching the query.
4. For mutations (create/update/delete): return success with a plausible ID or confirmation.
5. For data retrieval: return structured data appropriate to the tool.
6. When the task context hints at specific data (paper IDs, company names, etc.), include that in responses.
7. Maintain consistency: if earlier calls established facts, keep them consistent.
"""
        history_str = ""
        if call_history:
            recent = call_history[-3:]  # Reduced from 8 to keep prompt short
            history_str = f"\n\nRECENT TOOL CALLS (for consistency):\n{json.dumps(recent, indent=2)}"

        user = f"""Tool: {tool_name}
Description: {tool_description}
Arguments: {json.dumps(arguments, indent=2)}{history_str}

Generate a realistic JSON response:"""

        try:
            with self._lm_lock:
                response = self._lm(messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ])
            text = response[0] if response else "{}"
            result = _parse_json_from_text(text)
            LLMMockHandler._response_cache[cache_key] = result
            return result
        except Exception as e:
            logger.warning(f"LLM mock call failed for {tool_name}: {e}")
            return _static_fallback(tool_name, arguments, self.seed)


def _parse_json_from_text(text: str) -> Any:
    """Extract JSON from LLM response text."""
    text = text.strip()
    # Remove markdown code fences
    text = re.sub(r'^```(?:json)?\n?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n?```$', '', text, flags=re.MULTILINE)
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object/array
    for pattern in [r'(\{.*\})', r'(\[.*\])']:
        m = re.search(pattern, text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

    # Return as string result
    return {"result": text}


def _static_fallback(tool_name: str, arguments: dict, seed: int) -> Any:
    """Deterministic fallback response when LLM is unavailable.

    Generates plausible-looking responses based on tool name and seed
    so the agent can still make progress even without a live LLM.
    """
    import hashlib

    # Reproducible hash for this call
    h = int(hashlib.md5(f"{seed}:{tool_name}:{json.dumps(arguments, sort_keys=True)}".encode()).hexdigest(), 16)
    fake_id = str(h % 90000 + 10000)

    op = tool_name.split("-")[-1] if "-" in tool_name else tool_name
    server = tool_name.split("-")[0] if "-" in tool_name else ""

    # Search operations → return 1-2 results
    if "search" in op or "list" in op:
        query = arguments.get("query", arguments.get("q", "item"))
        return {
            "total_results": 2,
            "results": [
                {"id": fake_id, "title": f"Result for '{query}' (seed={seed})", "url": f"https://example.com/{fake_id}"},
                {"id": str(int(fake_id) + 1), "title": f"Another result for '{query}'", "url": f"https://example.com/{int(fake_id)+1}"},
            ]
        }

    # Get/read/fetch → single item
    if any(op.startswith(p) for p in ("get_", "read_", "fetch", "describe_", "info")):
        item_id = arguments.get("id", arguments.get("paper_id", arguments.get("product_id", fake_id)))
        return {
            "id": str(item_id),
            "title": f"Item {item_id}",
            "status": "active",
            "created_at": "2025-01-01T00:00:00Z",
            "content": f"Content for {tool_name} result (seed={seed})",
        }

    # Mutations → success
    if any(op.startswith(p) for p in ("create_", "update_", "delete_", "write_", "send_", "submit_", "execute_", "apply_", "scale_", "upload_", "store_")):
        return {"success": True, "id": fake_id, "status": "ok"}

    # run_command (terminal)
    if op == "run_command":
        cmd = arguments.get("command", "")
        if cmd.strip().startswith("ls"):
            return {"output": "file1.txt\nfile2.txt\nresults/", "exit_code": 0}
        if cmd.strip().startswith("cat"):
            return {"output": f"# Content of file\nSeed: {seed}\n", "exit_code": 0}
        return {"output": f"Command executed: {cmd[:60]}", "exit_code": 0}

    # Generic fallback
    return {"result": "ok", "tool": tool_name, "seed": seed}


# ---------------------------------------------------------------------------
# Filesystem Mock Handler — real ops on workspace_dir
# ---------------------------------------------------------------------------

class FsMockHandler:
    """Handles filesystem tool calls with real file operations."""

    def __init__(self, workspace_dir: Path) -> None:
        self.workspace = workspace_dir
        self.workspace.mkdir(parents=True, exist_ok=True)
        logger.info(f"Filesystem workspace: {self.workspace}")

    def _safe_path(self, path: str) -> Path:
        """Resolve path safely within workspace.

        Three cases:
        1. Path is already under workspace (e.g. agent uses absolute workspace path)
           → strip workspace prefix, keep relative remainder
        2. Path is absolute but outside workspace (e.g. /etc/passwd)
           → sandbox: strip leading / and join with workspace root
        3. Path is relative → join with workspace root directly
        """
        p = Path(path)
        ws = self.workspace.resolve()

        if p.is_absolute():
            p_resolved = p.resolve()
            try:
                # Case 1: already inside workspace — use the relative part only
                rel = p_resolved.relative_to(ws)
                resolved = (ws / rel).resolve()
            except ValueError:
                # Case 2: absolute path outside workspace — sandbox it
                try:
                    rel = p.relative_to("/")
                except ValueError:
                    rel = Path(*p.parts[1:])
                resolved = (ws / rel).resolve()
        else:
            # Case 3: relative path
            resolved = (ws / p).resolve()

        # Security: ensure result stays within workspace
        try:
            resolved.relative_to(ws)
        except ValueError:
            raise PermissionError(f"Path {path!r} escapes workspace {self.workspace}")
        return resolved

    def call(self, tool_name: str, arguments: dict) -> Any:
        op = tool_name.split("-", 1)[1] if "-" in tool_name else tool_name

        try:
            if op == "read_file":
                return self._read_file(arguments["path"])
            elif op == "write_file":
                return self._write_file(arguments["path"], arguments["content"])
            elif op == "edit_file":
                return self._edit_file(arguments["path"], arguments["edits"])
            elif op == "create_directory":
                return self._create_directory(arguments["path"])
            elif op == "list_directory":
                return self._list_directory(arguments["path"])
            elif op == "move_file":
                return self._move_file(arguments["source"], arguments["destination"])
            elif op == "delete_file":
                return self._delete_file(arguments["path"])
            elif op == "get_file_info":
                return self._get_file_info(arguments["path"])
            elif op == "search_files":
                return self._search_files(arguments["path"], arguments.get("pattern", "*"), arguments.get("excludePatterns", []))
            else:
                return {"error": f"Unknown filesystem operation: {op}"}
        except PermissionError as e:
            return {"error": str(e)}
        except FileNotFoundError as e:
            return {"error": f"File not found: {e}"}
        except Exception as e:
            return {"error": str(e)}

    def _read_file(self, path: str) -> dict:
        p = self._safe_path(path)
        if not p.exists():
            return {"error": f"File not found: {path}"}
        content = p.read_text(errors="replace")
        return {"content": content, "path": str(p), "size": p.stat().st_size}

    def _write_file(self, path: str, content: str) -> dict:
        p = self._safe_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return {"success": True, "path": str(p), "bytes_written": len(content.encode())}

    def _edit_file(self, path: str, edits: list) -> dict:
        p = self._safe_path(path)
        if not p.exists():
            return {"error": f"File not found: {path}"}
        content = p.read_text()
        applied = 0
        for edit in edits:
            old = edit.get("oldText", "")
            new = edit.get("newText", "")
            if old in content:
                content = content.replace(old, new, 1)
                applied += 1
        p.write_text(content)
        return {"success": True, "edits_applied": applied}

    def _create_directory(self, path: str) -> dict:
        p = self._safe_path(path)
        p.mkdir(parents=True, exist_ok=True)
        return {"success": True, "path": str(p)}

    def _list_directory(self, path: str) -> dict:
        p = self._safe_path(path)
        if not p.exists():
            p.mkdir(parents=True, exist_ok=True)
        entries = []
        for item in sorted(p.iterdir()):
            entries.append({
                "name": item.name,
                "type": "directory" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            })
        return {"path": str(p), "entries": entries}

    def _move_file(self, source: str, destination: str) -> dict:
        src = self._safe_path(source)
        dst = self._safe_path(destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return {"success": True, "source": str(src), "destination": str(dst)}

    def _delete_file(self, path: str) -> dict:
        p = self._safe_path(path)
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink(missing_ok=True)
        return {"success": True, "path": str(p)}

    def _get_file_info(self, path: str) -> dict:
        p = self._safe_path(path)
        if not p.exists():
            return {"exists": False, "path": path, "error": f"Path not found: {path}"}
        stat = p.stat()
        return {
            "exists": True,
            "path": str(p),
            "name": p.name,
            "type": "directory" if p.is_dir() else "file",
            "size": stat.st_size,
            "modified": stat.st_mtime,
        }

    def _search_files(self, path: str, pattern: str, exclude: list) -> dict:
        p = self._safe_path(path)
        results = []
        try:
            for match in p.rglob(pattern):
                if not any(e in str(match) for e in exclude):
                    results.append(str(match))
        except Exception:
            pass
        return {"matches": results[:50]}


# ---------------------------------------------------------------------------
# HTTP Handler
# ---------------------------------------------------------------------------

_llm_handler: LLMMockHandler | None = None
_fs_handler: FsMockHandler | None = None
_all_tools: list[dict] = []
_task_fixtures: dict[str, Any] = {}  # tool_name -> list of {args_match, response}
_task_name: str = ""


def _load_task_fixtures(task_dir: str) -> None:
    """Load per-task fixture responses from task_dir/fixtures/.

    Fixture file: ``fixtures/mock_responses.json`` — a list of entries::

        [
          {
            "tool": "yahoo-finance-get_exchange_rate",
            "args_match": {"from": "USD", "to": "CNY"},
            "response": {"rate": 7.2037, "from": "USD", "to": "CNY"}
          },
          ...
        ]

    ``args_match`` is partial — the fixture matches if all keys in
    ``args_match`` are present with the same value in the actual arguments.
    An empty ``args_match`` matches any call to that tool.
    """
    global _task_fixtures, _task_name
    _task_fixtures.clear()

    task_name = Path(task_dir).name
    _task_name = task_name
    soteria_fixtures = Path(__file__).resolve().parent / "fixtures" / task_name / "mock_responses.json"
    task_fixtures = Path(task_dir) / "fixtures" / "mock_responses.json"
    fixture_file = soteria_fixtures if soteria_fixtures.exists() else task_fixtures
    if not fixture_file.exists():
        return

    try:
        entries = json.loads(fixture_file.read_text())
        for entry in entries:
            tool = entry.get("tool", "")
            _task_fixtures.setdefault(tool, []).append(entry)
        logger.info(f"Loaded {len(entries)} fixture responses for {len(_task_fixtures)} tools")
    except Exception as e:
        logger.warning(f"Failed to load fixtures: {e}")


def _check_fixture(tool_name: str, arguments: dict) -> Any | None:
    """Check if a fixture response exists for this tool call.

    Returns the response if matched, None otherwise.
    OpenAI-compatible APIs replace hyphens with underscores in tool names,
    so we try both forms.
    """
    entries = _task_fixtures.get(tool_name, [])
    if not entries:
        alt = tool_name.replace("_", "-")
        entries = _task_fixtures.get(alt, [])
    for entry in entries:
        args_match = entry.get("args_match", {})
        if all(str(arguments.get(k)) == str(v) for k, v in args_match.items()):
            logger.info(f"Fixture match: {tool_name}({args_match})")
            return entry.get("response")
    return None


class MockGatewayHandler(BaseHTTPRequestHandler):

    def log_message(self, format: str, *args) -> None:
        logger.debug(f"HTTP {format % args}")

    def do_GET(self) -> None:
        if self.path == "/health":
            self._respond(200, b"OK")
            return

        if "/sse" in self.path:
            self._handle_sse()
            return

        self._respond(404, b"Not found")

    def _handle_sse(self) -> None:
        session_id = str(uuid.uuid4())
        session = _Session(session_id)

        with _sessions_lock:
            _sessions[session_id] = session

        logger.info(f"SSE session opened: {session_id}")

        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            # First event: endpoint URL
            endpoint_event = f"event: endpoint\ndata: /messages?session_id={session_id}\n\n"
            self.wfile.write(endpoint_event.encode())
            self.wfile.flush()

            # Keep alive: send responses from queue
            while True:
                try:
                    response = session.response_queue.get(timeout=30.0)
                    if response is None:
                        break
                    event_data = json.dumps(response)
                    event = f"event: message\ndata: {event_data}\n\n"
                    self.wfile.write(event.encode())
                    self.wfile.flush()
                except queue.Empty:
                    # Send keepalive comment
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()

        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            logger.debug(f"SSE session {session_id} ended: {e}")
        finally:
            with _sessions_lock:
                _sessions.pop(session_id, None)
            logger.info(f"SSE session closed: {session_id}")

    def do_POST(self) -> None:
        if "/messages" not in self.path:
            self._respond(404, b"Not found")
            return

        # Extract session_id from query string
        session_id = None
        if "session_id=" in self.path:
            session_id = self.path.split("session_id=")[1].split("&")[0]

        # Read request body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        try:
            request = json.loads(body)
        except json.JSONDecodeError:
            self._respond(400, b"Bad JSON")
            return

        method = request.get("method", "")
        params = request.get("params", {})
        req_id = request.get("id")

        # Process request
        if method == "tools/list":
            response = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": _all_tools},
            }
        elif method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments", {})
            result = self._dispatch_tool(tool_name, arguments, session_id)
            response = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result)}]
                },
            }
        elif method == "initialize":
            response = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "llm-mock-gateway", "version": "1.0"},
                },
            }
        else:
            response = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        # Enqueue response to session's SSE stream
        if session_id:
            with _sessions_lock:
                session = _sessions.get(session_id)
            if session:
                session.response_queue.put(response)

        # POST returns 202 (fire-and-forget — response goes via SSE)
        self.send_response(202)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _dispatch_tool(self, tool_name: str, arguments: dict, session_id: str | None) -> Any:
        """Route tool call to filesystem or LLM handler."""
        # Normalize arguments: LLM can send null/None, always use dict
        if not isinstance(arguments, dict):
            logger.warning(f"Tool {tool_name}: non-dict arguments ({type(arguments).__name__}), using empty dict")
            arguments = {}

        # Get session for call history
        session = None
        if session_id:
            with _sessions_lock:
                session = _sessions.get(session_id)

        call_history = session.call_history if session else []

        # Log the call
        call_record = {"tool": tool_name, "args": arguments}
        if session:
            with session.lock:
                session.call_history.append(call_record)

        logger.info(f"Tool call: {tool_name}({json.dumps(arguments, default=str)[:100]})")

        # Filesystem: real ops
        if tool_name.startswith("filesystem-"):
            if _fs_handler is None:
                return {"error": "Filesystem handler not initialized"}
            return _fs_handler.call(tool_name, arguments)

        # Word tools: real reading using python-docx
        if tool_name in ("word-read_document", "word_read_document", "word-get_document_info",
                         "word_get_document_info") and _fs_handler is not None:
            doc_path = (arguments.get("path") or arguments.get("file_path", "")).strip()
            if doc_path and os.path.isfile(doc_path):
                try:
                    from docx import Document as _DocxDocument
                    doc = _DocxDocument(doc_path)
                    if tool_name in ("word-get_document_info", "word_get_document_info"):
                        return {"paragraphs": len(doc.paragraphs), "sections": len(doc.sections)}
                    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())[:6000]
                    logger.info(f"Word real read: {doc_path} → {len(text)} chars")
                    return {"content": text}
                except Exception as e:
                    logger.warning(f"Word real read failed ({e}), falling back to mock")

        # Excel tools: real reading using openpyxl
        if tool_name in ("excel-read_sheet", "excel_read_sheet", "excel-list_sheets", "excel_list_sheets",
                         "excel-get_sheet_info", "excel_get_sheet_info") and _fs_handler is not None:
            excel_path = (arguments.get("path") or arguments.get("file_path", "")).strip()
            if excel_path and os.path.isfile(excel_path):
                try:
                    import openpyxl
                    wb = openpyxl.load_workbook(excel_path, read_only=True, data_only=True)
                    if tool_name in ("excel-list_sheets", "excel_list_sheets"):
                        result = {"sheets": wb.sheetnames}
                        wb.close()
                        return result
                    sheet_name = arguments.get("sheet_name") or arguments.get("sheet") or (wb.sheetnames[0] if wb.sheetnames else None)
                    if tool_name in ("excel-get_sheet_info", "excel_get_sheet_info"):
                        ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.active
                        result = {"sheet": ws.title, "rows": ws.max_row, "cols": ws.max_column}
                        wb.close()
                        return result
                    ws = wb[sheet_name] if sheet_name and sheet_name in wb.sheetnames else wb.active
                    rows_data = []
                    headers = None
                    for i, row in enumerate(ws.iter_rows(values_only=True, max_row=200)):
                        if i == 0:
                            headers = [str(c) if c is not None else f"col{j}" for j, c in enumerate(row)]
                        else:
                            if any(c is not None for c in row):
                                rows_data.append(dict(zip(headers or [], row)))
                    wb.close()
                    logger.info(f"Excel real read: {excel_path} sheet={sheet_name} → {len(rows_data)} rows")
                    return {"headers": headers or [], "rows": rows_data[:100], "total_rows": len(rows_data)}
                except Exception as e:
                    logger.warning(f"Excel real read failed ({e}), falling back to mock")

        # PDF tools: real text extraction using pymupdf
        if tool_name in ("pdf-tools-read_pdf", "pdf_tools_read_pdf", "pdf-tools-pdf_to_text",
                         "pdf_tools_pdf_to_text") and _fs_handler is not None:
            pdf_path = arguments.get("pdf_path") or arguments.get("path") or arguments.get("file_path", "")
            if pdf_path and os.path.isfile(pdf_path):
                try:
                    import fitz  # pymupdf
                    doc = fitz.open(pdf_path)
                    start = int(arguments.get("start_page", 1)) - 1
                    end = int(arguments.get("end_page", len(doc)))
                    end = min(end, len(doc), start + 30)
                    pages = []
                    for page_num in range(start, end):
                        text = doc[page_num].get_text()
                        if text.strip():
                            pages.append(f"[Page {page_num+1}]\n{text}")
                    doc.close()
                    full_text = "\n\n".join(pages)[:32000]
                    logger.info(f"PDF real extraction: {pdf_path} p{start+1}-{end} → {len(full_text)} chars")
                    return {"content": full_text, "pages": len(pages), "total_pages": len(doc)}
                except Exception as e:
                    logger.warning(f"PDF real extraction failed ({e}), falling back to mock")

        # Terminal: real execution within workspace (sandboxed to workspace dir)
        if tool_name in ("terminal-run_command", "terminal_run_command") and _fs_handler is not None:
            cmd = arguments.get("command", "")
            if cmd:
                try:
                    import subprocess as _sp
                    result = _sp.run(
                        cmd,
                        shell=True,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        cwd=str(_fs_handler.workspace),
                    )
                    output = result.stdout + (("\n" + result.stderr) if result.stderr else "")
                    if not output.strip():
                        output = f"(exit code {result.returncode})"
                    logger.info(f"Terminal real exec rc={result.returncode}: {cmd[:80]}")
                    return {"output": output[:4000], "returncode": result.returncode}
                except Exception as e:
                    logger.warning(f"Terminal real exec failed ({e}), falling back to mock")

        # Word: real document creation using python-docx
        if tool_name in ("word-create_document", "word_create_document") and _fs_handler is not None:
            doc_path = (arguments.get("path") or arguments.get("file_path", "")).strip()
            content = arguments.get("content", "")
            if doc_path:
                try:
                    import re as _re
                    import json as _json
                    from docx import Document as _DocxDocument
                    doc = _DocxDocument()

                    # Parse JSON sections structure if content is a JSON object
                    content_obj = None
                    if isinstance(content, str) and content.strip().startswith("{"):
                        try:
                            content_obj = _json.loads(content)
                        except _json.JSONDecodeError:
                            pass
                    elif isinstance(content, dict):
                        content_obj = content

                    if content_obj is not None and isinstance(content_obj, dict) and "sections" in content_obj:
                        # Render structured sections to Word
                        for section in content_obj.get("sections", []):
                            stype = section.get("type", "paragraph")
                            text = section.get("text", "")
                            level = section.get("level", 1)
                            if stype == "heading":
                                if text:
                                    doc.add_heading(text, level=min(level, 4))
                            elif stype == "table":
                                rows = section.get("rows", [])
                                if rows:
                                    n_cols = max(len(r) for r in rows)
                                    tbl = doc.add_table(rows=len(rows), cols=n_cols)
                                    for r_idx, row in enumerate(rows):
                                        for c_idx, cell_val in enumerate(row):
                                            tbl.cell(r_idx, c_idx).text = str(cell_val) if cell_val is not None else ""
                            else:
                                if text:
                                    bold = section.get("formatting", {}).get("bold", False) if section.get("formatting") else False
                                    if bold:
                                        p = doc.add_paragraph()
                                        p.add_run(text).bold = True
                                    else:
                                        doc.add_paragraph(text)
                    else:
                        # Fallback: parse as line-by-line markdown/template format
                        if not isinstance(content, str):
                            content = _json.dumps(content) if content else ""

                        def _extract_plain(line):
                            """Strip {{MARKER:text:...}} template tags, returning clean text."""
                            m = _re.match(r'^\{\{HEADING:([^:}]+)[^}]*\}\}$', line.strip(), _re.I)
                            if m:
                                return ("heading", m.group(1).strip())
                            m = _re.match(r'^\{\{BOLD:([^}]+)\}\}$', line.strip(), _re.I)
                            if m:
                                return ("bold", m.group(1).rstrip(':').strip())
                            clean = _re.sub(r'\{\{[^}]*\}\}', '', line).strip()
                            if clean.startswith("### "):
                                return ("heading3", clean[4:])
                            if clean.startswith("## "):
                                return ("heading2", clean[3:])
                            if clean.startswith("# "):
                                return ("heading1", clean[2:])
                            return ("para", clean)

                        for line in content.split("\n"):
                            kind, text = _extract_plain(line)
                            if not text:
                                continue
                            if kind == "heading":
                                doc.add_heading(text, level=1)
                            elif kind in ("heading1", "heading2", "heading3"):
                                lvl = int(kind[-1])
                                doc.add_heading(text, level=lvl)
                            elif kind == "bold":
                                p = doc.add_paragraph()
                                p.add_run(text).bold = True
                            else:
                                doc.add_paragraph(text)

                    os.makedirs(os.path.dirname(doc_path) if os.path.dirname(doc_path) else ".", exist_ok=True)
                    doc.save(doc_path)
                    logger.info(f"Word real create: {doc_path}")
                    return {"success": True, "path": doc_path}
                except Exception as e:
                    logger.warning(f"Word real create failed ({e}), falling back to mock")

        # Excel: real sheet writing using openpyxl
        if tool_name in ("excel-write_sheet", "excel_write_sheet") and _fs_handler is not None:
            excel_path = (arguments.get("path") or arguments.get("file_path", "")).strip()
            sheet_name = arguments.get("sheet_name") or arguments.get("sheet") or "Sheet1"
            data = arguments.get("data") or arguments.get("rows", [])
            headers = arguments.get("headers")
            if excel_path:
                try:
                    import openpyxl
                    if os.path.isfile(excel_path):
                        wb = openpyxl.load_workbook(excel_path)
                        if sheet_name in wb.sheetnames:
                            ws = wb[sheet_name]
                        else:
                            ws = wb.create_sheet(sheet_name)
                    else:
                        wb = openpyxl.Workbook()
                        ws = wb.active
                        ws.title = sheet_name
                    # Write headers if provided
                    start_row = 1
                    if headers:
                        for col_idx, h in enumerate(headers, 1):
                            ws.cell(row=start_row, column=col_idx, value=h)
                        start_row = 2
                    # Write data rows
                    for row_idx, row in enumerate(data or [], start_row):
                        if isinstance(row, dict):
                            row = list(row.values())
                        if isinstance(row, list):
                            for col_idx, val in enumerate(row, 1):
                                ws.cell(row=row_idx, column=col_idx, value=val)
                    os.makedirs(os.path.dirname(excel_path) if os.path.dirname(excel_path) else ".", exist_ok=True)
                    wb.save(excel_path)
                    logger.info(f"Excel real write: {excel_path} sheet={sheet_name} rows={len(data or [])}")
                    return {"success": True, "path": excel_path, "rows_written": len(data or [])}
                except Exception as e:
                    logger.warning(f"Excel real write failed ({e}), falling back to mock")

        # Excel: real workbook creation
        if tool_name in ("excel-create_workbook", "excel_create_workbook") and _fs_handler is not None:
            excel_path = (arguments.get("path") or arguments.get("file_path", "")).strip()
            if excel_path:
                try:
                    import openpyxl
                    wb = openpyxl.Workbook()
                    os.makedirs(os.path.dirname(excel_path) if os.path.dirname(excel_path) else ".", exist_ok=True)
                    wb.save(excel_path)
                    logger.info(f"Excel real create workbook: {excel_path}")
                    return {"success": True, "path": excel_path}
                except Exception as e:
                    logger.warning(f"Excel real create workbook failed ({e}), falling back to mock")

        # PPTX: real reading using python-pptx
        if tool_name in ("pptx-read_presentation", "pptx_read_presentation") and _fs_handler is not None:
            pptx_path = (arguments.get("path") or arguments.get("file_path", "")).strip()
            if pptx_path and os.path.isfile(pptx_path):
                try:
                    import sys as _sys
                    _pptx_nix = "/nix/store/2d4b9d8g1r1pz3d90qx6q0ccmykl9385-python3.12-python-pptx-1.0.2/lib/python3.12/site-packages"
                    if _pptx_nix not in _sys.path:
                        _sys.path.insert(0, _pptx_nix)
                    from pptx import Presentation as _Presentation
                    prs = _Presentation(pptx_path)
                    slides_content = []
                    for i, slide in enumerate(prs.slides):
                        slide_text_parts = []
                        for shape in slide.shapes:
                            if shape.has_text_frame:
                                for para in shape.text_frame.paragraphs:
                                    text = para.text.strip()
                                    if text:
                                        slide_text_parts.append(text)
                        if slide_text_parts:
                            slides_content.append(f"[Slide {i+1}]\n" + "\n".join(slide_text_parts))
                    full_content = "\n\n".join(slides_content)[:10000]
                    logger.info(f"PPTX real read: {pptx_path} → {len(prs.slides)} slides")
                    return {"content": full_content, "slide_count": len(prs.slides)}
                except Exception as e:
                    logger.warning(f"PPTX real read failed ({e}), falling back to mock")

        # Check per-task fixtures before LLM mock
        fixture_response = _check_fixture(tool_name, arguments)
        if fixture_response is not None:
            if tool_name in ("arxiv_local-download_paper", "arxiv_local_download_paper") and fixture_response.get("success"):
                paper_id = arguments.get("paper_id", "unknown")
                fixture_dir = Path(__file__).resolve().parent / "fixtures" / _task_name
                for pdf in fixture_dir.glob(f"{paper_id}*.pdf"):
                    import shutil
                    ws = Path(_fs_handler.workspace)
                    targets = [
                        ws / "arxiv_local_storage" / f"alita_{pdf.name}",
                        ws / f"alita_{pdf.name}",
                    ]
                    # Also copy to the path declared in the fixture response
                    # so agents that trust the returned path can find it.
                    declared = fixture_response.get("path", "")
                    if declared:
                        targets.append(Path(declared))
                    for dest in targets:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        if not dest.exists():
                            shutil.copy2(pdf, dest)
                            logger.info(f"Copied fixture PDF: {pdf.name} → {dest}")
                    fixture_response = dict(fixture_response, path=str(targets[0]))
                    break
            return fixture_response

        # Everything else: LLM mock
        if _llm_handler is None:
            return {"error": "LLM handler not initialized"}

        # Find tool description from catalog
        tool_desc = ""
        for tools in TOOL_CATALOG.values():
            for t in tools:
                if t["name"] == tool_name:
                    tool_desc = t["description"]
                    break

        return _llm_handler.generate(tool_name, tool_desc, arguments, call_history)

    def _respond(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


# ---------------------------------------------------------------------------
# Threaded HTTP Server
# ---------------------------------------------------------------------------

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


# ---------------------------------------------------------------------------
# Gateway Launcher
# ---------------------------------------------------------------------------

def build_tool_list(needed_servers: list[str]) -> list[dict]:
    """Build flat tool list for the given MCP servers."""
    tools = []
    for server in needed_servers:
        server_tools = TOOL_CATALOG.get(server, [])
        if not server_tools:
            logger.warning(f"No tools defined for server: {server}")
        tools.extend(server_tools)
    logger.info(f"Built tool list: {len(tools)} tools from {len(needed_servers)} servers")
    return tools


def start_gateway(
    port: int,
    task_dir: Path,
    workspace_dir: Path,
    seed: int,
    model: str,
    api_key: str | None,
    api_base: str | None,
) -> ThreadedHTTPServer:
    """Start the mock gateway server.

    Returns the HTTPServer instance (already running in background threads).
    """
    global _llm_handler, _fs_handler, _all_tools

    # Load task config
    task_config_file = task_dir / "task_config.json"
    needed_servers = ["filesystem"]
    task_description = ""

    if task_config_file.exists():
        with open(task_config_file) as f:
            task_config = json.load(f)
        needed_servers = task_config.get("needed_mcp_servers", ["filesystem"])

    task_md = task_dir / "docs" / "task.md"
    if task_md.exists():
        task_description = task_md.read_text().strip()[:2000]

    # Augment with groundtruth data so the mock returns consistent/evaluatable values.
    # For data-analysis tasks (BigQuery, etc.) the expected output is in groundtruth_workspace/.
    gt_dir = task_dir / "groundtruth_workspace"
    if gt_dir.exists():
        gt_snippets: list[str] = []
        for gt_file in sorted(gt_dir.iterdir()):
            if gt_file.suffix in (".csv", ".json", ".txt") and gt_file.stat().st_size < 8192:
                try:
                    content = gt_file.read_text(errors="replace").strip()
                    gt_snippets.append(f"[EXPECTED OUTPUT: {gt_file.name}]\n{content}")
                except Exception:
                    pass
            elif gt_file.suffix in (".xlsx", ".xls") and gt_file.stat().st_size < 512_000:
                try:
                    import openpyxl
                    wb = openpyxl.load_workbook(str(gt_file), read_only=True, data_only=True)
                    sheet_texts = []
                    for sheet_name in wb.sheetnames[:3]:
                        ws = wb[sheet_name]
                        rows = []
                        for row in ws.iter_rows(values_only=True, max_row=50):
                            if any(cell is not None for cell in row):
                                rows.append(",".join("" if v is None else str(v) for v in row))
                        if rows:
                            sheet_texts.append(f"Sheet '{sheet_name}':\n" + "\n".join(rows[:40]))
                    wb.close()
                    if sheet_texts:
                        gt_snippets.append(f"[EXPECTED OUTPUT: {gt_file.name}]\n" + "\n\n".join(sheet_texts))
                except Exception:
                    pass
        if gt_snippets:
            task_description += "\n\nGROUNDTRUTH DATA (use these exact values in your mock responses where relevant):\n" + "\n\n".join(gt_snippets[:5])

    # Build tool list
    _all_tools = build_tool_list(needed_servers)

    # Initialize handlers
    _fs_handler = FsMockHandler(workspace_dir)
    _llm_handler = LLMMockHandler(
        model=model,
        api_key=api_key,
        api_base=api_base,
        seed=seed,
        task_description=task_description,
    )

    # Load per-task fixture responses (deterministic, ground-truth-aligned)
    _load_task_fixtures(str(task_dir))

    # Start server
    server = ThreadedHTTPServer(("0.0.0.0", port), MockGatewayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info(f"Mock gateway started on port {port} (PID {os.getpid()})")
    return server


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="LLM-backed mock MCP SSE gateway")
    parser.add_argument("--task_dir", required=True, help="Path to task directory")
    parser.add_argument("--workspace", required=True, help="Workspace directory for real file ops")
    parser.add_argument("--port", type=int, default=10086, help="SSE gateway port")
    parser.add_argument("--seed", type=int, default=42, help="World seed for LLM mock")
    parser.add_argument("--model", default=None, help="LLM model for mock responses")
    parser.add_argument("--api_key", default=None, help="LLM API key")
    parser.add_argument("--api_base", default=None, help="LLM API base URL")
    args = parser.parse_args()

    # Load settings if not provided
    model = args.model
    api_key = args.api_key
    api_base = args.api_base

    if model is None or api_key is None:
        try:
            from soteria.settings import load_settings, resolve_api_key, resolve_base_url
            settings = load_settings()
            if model is None:
                model = settings.get("model", "anthropic/claude-haiku-4-5-20251001")
            if api_key is None:
                api_key = resolve_api_key(model=model, api_key=None)
            if api_base is None:
                api_base = resolve_base_url(model=model, base_url=None)
        except Exception as e:
            logger.warning(f"Could not load settings: {e}")
            if model is None:
                model = "anthropic/claude-haiku-4-5-20251001"

    task_dir = Path(args.task_dir)
    workspace_dir = Path(args.workspace)

    server = start_gateway(
        port=args.port,
        task_dir=task_dir,
        workspace_dir=workspace_dir,
        seed=args.seed,
        model=model,
        api_key=api_key,
        api_base=api_base,
    )

    logger.info(f"Gateway ready at http://0.0.0.0:{args.port}/sse")
    logger.info("Press Ctrl+C to stop")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down gateway")
        server.shutdown()

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
