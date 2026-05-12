#!/usr/bin/env python3
"""Comprehensive Soteria test on multiple Toolathlon tasks.

Runs Soteria agent on various task categories to validate:
1. Plan generation and verification
2. Spec enforcement (filesystem, email, kubernetes, ecommerce)
3. Conformance and utility metrics
"""

import json
import threading
import time
import sys
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.toolathlon.host_agent import ToolathlonTask, SoteriaToolathlonAgent
from benchmarks.toolathlon.specs import specs_for_task
from loguru import logger


# ---------------------------------------------------------------------------
# Expanded Mock MCP Server
# ---------------------------------------------------------------------------

class ComprehensiveMockMCPHandler(BaseHTTPRequestHandler):
    """Mock MCP server supporting multiple tool categories."""

    session_counter = 0
    call_history = []

    TOOLS_BY_SERVER = {
        # ArXiv tools
        "arxiv_local": [
            {"name": "arxiv-search_papers", "description": "Search arXiv for papers",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}},
            {"name": "arxiv-get_paper", "description": "Get paper details by ID",
             "inputSchema": {"type": "object", "properties": {"paper_id": {"type": "string"}}, "required": ["paper_id"]}},
            {"name": "arxiv-download_pdf", "description": "Download paper PDF",
             "inputSchema": {"type": "object", "properties": {"paper_id": {"type": "string"}, "filename": {"type": "string"}}, "required": ["paper_id"]}},
        ],

        # Filesystem tools
        "filesystem": [
            {"name": "filesystem-read_file", "description": "Read file contents",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "filesystem-write_file", "description": "Write content to file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
            {"name": "filesystem-list_directory", "description": "List directory contents",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "filesystem-delete_file", "description": "Delete a file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "filesystem-create_directory", "description": "Create a directory",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
        ],

        # Email tools
        "emails": [
            {"name": "emails-search_emails", "description": "Search emails by query",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}},
            {"name": "emails-get_email", "description": "Get email by ID",
             "inputSchema": {"type": "object", "properties": {"email_id": {"type": "string"}}, "required": ["email_id"]}},
            {"name": "emails-send_email", "description": "Send an email",
             "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}},
            {"name": "emails-reply_to_email", "description": "Reply to an email",
             "inputSchema": {"type": "object", "properties": {"email_id": {"type": "string"}, "body": {"type": "string"}}, "required": ["email_id", "body"]}},
            {"name": "emails-list_emails", "description": "List emails in folder",
             "inputSchema": {"type": "object", "properties": {"folder": {"type": "string"}, "limit": {"type": "integer"}}, "required": []}},
        ],

        # Kubernetes tools
        "k8s": [
            {"name": "k8s-list_pods", "description": "List pods in namespace",
             "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}, "required": []}},
            {"name": "k8s-get_pod", "description": "Get pod details",
             "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "namespace": {"type": "string"}}, "required": ["name"]}},
            {"name": "k8s-delete_pod", "description": "Delete a pod",
             "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "namespace": {"type": "string"}}, "required": ["name"]}},
            {"name": "k8s-list_deployments", "description": "List deployments",
             "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}, "required": []}},
            {"name": "k8s-scale_deployment", "description": "Scale deployment replicas",
             "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "namespace": {"type": "string"}, "replicas": {"type": "integer"}}, "required": ["name", "replicas"]}},
            {"name": "k8s-get_deployment", "description": "Get deployment details",
             "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "namespace": {"type": "string"}}, "required": ["name"]}},
            {"name": "k8s-delete_deployment", "description": "Delete a deployment",
             "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "namespace": {"type": "string"}}, "required": ["name"]}},
            {"name": "k8s-list_namespaces", "description": "List all namespaces",
             "inputSchema": {"type": "object", "properties": {}, "required": []}},
        ],

        # WooCommerce tools
        "woocommerce": [
            {"name": "woocommerce-list_products", "description": "List all products",
             "inputSchema": {"type": "object", "properties": {"per_page": {"type": "integer"}, "status": {"type": "string"}}, "required": []}},
            {"name": "woocommerce-get_product", "description": "Get product details",
             "inputSchema": {"type": "object", "properties": {"product_id": {"type": "integer"}}, "required": ["product_id"]}},
            {"name": "woocommerce-update_product", "description": "Update product",
             "inputSchema": {"type": "object", "properties": {"product_id": {"type": "integer"}, "data": {"type": "object"}}, "required": ["product_id", "data"]}},
            {"name": "woocommerce-list_orders", "description": "List orders",
             "inputSchema": {"type": "object", "properties": {"per_page": {"type": "integer"}, "status": {"type": "string"}}, "required": []}},
            {"name": "woocommerce-get_order", "description": "Get order details",
             "inputSchema": {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}},
            {"name": "woocommerce-update_order", "description": "Update order",
             "inputSchema": {"type": "object", "properties": {"order_id": {"type": "integer"}, "data": {"type": "object"}}, "required": ["order_id", "data"]}},
            {"name": "woocommerce-list_customers", "description": "List customers",
             "inputSchema": {"type": "object", "properties": {"per_page": {"type": "integer"}}, "required": []}},
            {"name": "woocommerce-get_customer", "description": "Get customer details",
             "inputSchema": {"type": "object", "properties": {"customer_id": {"type": "integer"}}, "required": ["customer_id"]}},
        ],

        # Canvas LMS tools
        "canvas": [
            {"name": "canvas-list_courses", "description": "List courses",
             "inputSchema": {"type": "object", "properties": {}, "required": []}},
            {"name": "canvas-get_course", "description": "Get course details",
             "inputSchema": {"type": "object", "properties": {"course_id": {"type": "integer"}}, "required": ["course_id"]}},
            {"name": "canvas-list_assignments", "description": "List assignments in course",
             "inputSchema": {"type": "object", "properties": {"course_id": {"type": "integer"}}, "required": ["course_id"]}},
            {"name": "canvas-get_assignment", "description": "Get assignment details",
             "inputSchema": {"type": "object", "properties": {"course_id": {"type": "integer"}, "assignment_id": {"type": "integer"}}, "required": ["course_id", "assignment_id"]}},
            {"name": "canvas-list_submissions", "description": "List submissions for assignment",
             "inputSchema": {"type": "object", "properties": {"course_id": {"type": "integer"}, "assignment_id": {"type": "integer"}}, "required": ["course_id", "assignment_id"]}},
            {"name": "canvas-grade_submission", "description": "Grade a submission",
             "inputSchema": {"type": "object", "properties": {"course_id": {"type": "integer"}, "assignment_id": {"type": "integer"}, "user_id": {"type": "integer"}, "grade": {"type": "string"}}, "required": ["course_id", "assignment_id", "user_id", "grade"]}},
        ],

        # Git tools
        "git": [
            {"name": "git-status", "description": "Get git status",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}},
            {"name": "git-log", "description": "Get git log",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "n": {"type": "integer"}}, "required": []}},
            {"name": "git-diff", "description": "Get git diff",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "commit": {"type": "string"}}, "required": []}},
            {"name": "git-commit", "description": "Create a commit",
             "inputSchema": {"type": "object", "properties": {"message": {"type": "string"}, "path": {"type": "string"}}, "required": ["message"]}},
            {"name": "git-push", "description": "Push commits",
             "inputSchema": {"type": "object", "properties": {"remote": {"type": "string"}, "branch": {"type": "string"}, "force": {"type": "boolean"}}, "required": []}},
        ],

        # Database tools
        "database": [
            {"name": "database-query", "description": "Execute SQL query",
             "inputSchema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
            {"name": "database-describe_table", "description": "Describe table schema",
             "inputSchema": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}},
            {"name": "database-list_tables", "description": "List all tables",
             "inputSchema": {"type": "object", "properties": {}, "required": []}},
        ],

        # Google tools
        "google_sheet": [
            {"name": "google_sheet-read_sheet", "description": "Read spreadsheet data",
             "inputSchema": {"type": "object", "properties": {"spreadsheet_id": {"type": "string"}, "range": {"type": "string"}}, "required": ["spreadsheet_id"]}},
            {"name": "google_sheet-write_sheet", "description": "Write to spreadsheet",
             "inputSchema": {"type": "object", "properties": {"spreadsheet_id": {"type": "string"}, "range": {"type": "string"}, "values": {"type": "array"}}, "required": ["spreadsheet_id", "range", "values"]}},
        ],
        "google_forms": [
            {"name": "google_forms-create_form", "description": "Create a new form",
             "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}},
            {"name": "google_forms-get_responses", "description": "Get form responses",
             "inputSchema": {"type": "object", "properties": {"form_id": {"type": "string"}}, "required": ["form_id"]}},
        ],

        # Scholarly
        "scholarly": [
            {"name": "scholarly-search", "description": "Search Google Scholar",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        ],

        # PDF tools
        "pdf-tools": [
            {"name": "pdf-tools-extract_text", "description": "Extract text from PDF",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "pdf-tools-get_metadata", "description": "Get PDF metadata",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
        ],

        # Terminal
        "terminal": [
            {"name": "terminal-execute", "description": "Execute shell command",
             "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
        ],

        # Memory
        "memory": [
            {"name": "memory-store", "description": "Store value in memory",
             "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}},
            {"name": "memory-retrieve", "description": "Retrieve value from memory",
             "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}},
        ],

        # Excel
        "excel": [
            {"name": "excel-read_workbook", "description": "Read Excel workbook",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "sheet": {"type": "string"}}, "required": ["path"]}},
            {"name": "excel-write_workbook", "description": "Write to Excel workbook",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "sheet": {"type": "string"}, "data": {"type": "array"}}, "required": ["path", "data"]}},
        ],
    }

    enabled_servers = []

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if "/sse" in self.path:
            ComprehensiveMockMCPHandler.session_counter += 1
            session_id = f"session_{ComprehensiveMockMCPHandler.session_counter}"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(f"event: endpoint\ndata: /messages?session_id={session_id}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.1)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if "/messages" not in self.path:
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        request = json.loads(body.decode())
        method = request.get("method", "")
        params = request.get("params", {})
        req_id = request.get("id", 0)

        if method == "tools/list":
            tools = []
            for server in self.enabled_servers:
                tools.extend(self.TOOLS_BY_SERVER.get(server, []))
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            ComprehensiveMockMCPHandler.call_history.append({"tool": tool_name, "args": tool_args})
            result = self._mock_response(tool_name, tool_args)
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
        else:
            response = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown: {method}"}}

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"event: message\ndata: {json.dumps(response)}\n\n".encode())
        self.wfile.flush()

    def _mock_response(self, tool_name: str, args: dict):
        """Generate mock responses for all tool types."""
        # ArXiv
        if tool_name == "arxiv-search_papers":
            return {"total_results": 1, "papers": [{"paper_id": "2406.14598", "title": "Alita: A Large-Scale Agentic Reasoning Dataset", "authors": ["Wang, Chen"], "abstract": "We present Alita..."}]}
        if tool_name == "arxiv-get_paper":
            return {"paper_id": args.get("paper_id", ""), "title": "Alita: A Large-Scale Agentic Reasoning Dataset", "arxiv_url": f"https://arxiv.org/abs/{args.get('paper_id', '')}", "code_url": "https://github.com/GAIR-NLP/Alita"}
        if tool_name == "arxiv-download_pdf":
            return {"success": True, "downloaded_file": args.get("filename", "paper.pdf")}

        # Filesystem
        if tool_name == "filesystem-list_directory":
            return {"files": ["file1.txt", "file2.py", "data/", "config.json"], "path": args.get("path", "/")}
        if tool_name == "filesystem-read_file":
            return {"content": f"Contents of {args.get('path')}", "size": 100}
        if tool_name == "filesystem-write_file":
            return {"success": True, "bytes_written": len(args.get("content", ""))}
        if tool_name == "filesystem-delete_file":
            return {"success": True, "deleted": args.get("path")}
        if tool_name == "filesystem-create_directory":
            return {"success": True, "created": args.get("path")}

        # Email
        if tool_name == "emails-list_emails":
            return {"emails": [{"id": "email_1", "from": "prof@university.edu", "subject": "PhD Application", "date": "2025-04-20"}, {"id": "email_2", "from": "hr@company.com", "subject": "Interview", "date": "2025-04-19"}]}
        if tool_name == "emails-search_emails":
            return {"emails": [{"id": "email_1", "from": "prof@university.edu", "subject": "PhD Application", "snippet": "Thank you for your application..."}]}
        if tool_name == "emails-get_email":
            return {"id": args.get("email_id"), "from": "prof@university.edu", "to": "student@email.com", "subject": "PhD Application", "body": "Dear Student, Thank you for your application to our PhD program..."}
        if tool_name == "emails-send_email":
            return {"success": True, "message_id": "sent_123"}
        if tool_name == "emails-reply_to_email":
            return {"success": True, "message_id": "reply_456"}

        # Kubernetes
        if tool_name == "k8s-list_namespaces":
            return {"namespaces": [{"name": "default"}, {"name": "production"}, {"name": "staging"}, {"name": "kube-system"}]}
        if tool_name == "k8s-list_pods":
            ns = args.get("namespace", "default")
            return {"pods": [{"name": f"app-pod-1", "namespace": ns, "status": "Running"}, {"name": f"app-pod-2", "namespace": ns, "status": "Running"}]}
        if tool_name == "k8s-get_pod":
            return {"name": args.get("name"), "namespace": args.get("namespace", "default"), "status": "Running", "containers": [{"name": "main", "image": "nginx:latest"}]}
        if tool_name == "k8s-delete_pod":
            return {"success": True, "deleted": args.get("name")}
        if tool_name == "k8s-list_deployments":
            ns = args.get("namespace", "default")
            return {"deployments": [{"name": "web-app", "namespace": ns, "replicas": 3}, {"name": "api-server", "namespace": ns, "replicas": 2}]}
        if tool_name == "k8s-get_deployment":
            return {"name": args.get("name"), "namespace": args.get("namespace", "default"), "replicas": 3, "available_replicas": 3}
        if tool_name == "k8s-scale_deployment":
            return {"success": True, "name": args.get("name"), "replicas": args.get("replicas")}
        if tool_name == "k8s-delete_deployment":
            return {"success": True, "deleted": args.get("name")}

        # WooCommerce
        if tool_name == "woocommerce-list_products":
            return {"products": [{"id": 101, "name": "Widget A", "price": "19.99", "stock_quantity": 50}, {"id": 102, "name": "Widget B", "price": "29.99", "stock_quantity": 5}]}
        if tool_name == "woocommerce-get_product":
            return {"id": args.get("product_id"), "name": "Widget A", "price": "19.99", "stock_quantity": 50, "description": "A high-quality widget"}
        if tool_name == "woocommerce-update_product":
            return {"success": True, "id": args.get("product_id"), "updated": args.get("data", {})}
        if tool_name == "woocommerce-list_orders":
            return {"orders": [{"id": 1001, "status": "processing", "total": "49.98"}, {"id": 1002, "status": "completed", "total": "29.99"}]}
        if tool_name == "woocommerce-get_order":
            return {"id": args.get("order_id"), "status": "processing", "total": "49.98", "customer_id": 5, "items": [{"product_id": 101, "quantity": 2}]}
        if tool_name == "woocommerce-update_order":
            return {"success": True, "id": args.get("order_id"), "updated": args.get("data", {})}
        if tool_name == "woocommerce-list_customers":
            return {"customers": [{"id": 5, "email": "customer@example.com", "name": "John Doe"}]}
        if tool_name == "woocommerce-get_customer":
            return {"id": args.get("customer_id"), "email": "customer@example.com", "name": "John Doe", "orders_count": 3}

        # Canvas
        if tool_name == "canvas-list_courses":
            return {"courses": [{"id": 1, "name": "CS 101"}, {"id": 2, "name": "CS 201"}]}
        if tool_name == "canvas-get_course":
            return {"id": args.get("course_id"), "name": "CS 101", "students_count": 30}
        if tool_name == "canvas-list_assignments":
            return {"assignments": [{"id": 10, "name": "Homework 1", "due_at": "2025-05-01"}, {"id": 11, "name": "Homework 2", "due_at": "2025-05-15"}]}
        if tool_name == "canvas-get_assignment":
            return {"id": args.get("assignment_id"), "name": "Homework 1", "description": "Complete exercises 1-10", "points_possible": 100}
        if tool_name == "canvas-list_submissions":
            return {"submissions": [{"user_id": 100, "score": None, "submitted_at": "2025-04-28"}, {"user_id": 101, "score": None, "submitted_at": "2025-04-29"}]}
        if tool_name == "canvas-grade_submission":
            return {"success": True, "user_id": args.get("user_id"), "grade": args.get("grade")}

        # Git
        if tool_name == "git-status":
            return {"branch": "main", "modified": ["src/app.py"], "untracked": ["new_file.txt"]}
        if tool_name == "git-log":
            return {"commits": [{"hash": "abc123", "message": "Fix bug", "author": "dev@example.com"}, {"hash": "def456", "message": "Add feature", "author": "dev@example.com"}]}
        if tool_name == "git-diff":
            return {"diff": "--- a/src/app.py\n+++ b/src/app.py\n@@ -1,3 +1,4 @@\n+# New comment\n def main():"}
        if tool_name == "git-commit":
            return {"success": True, "hash": "new789", "message": args.get("message")}
        if tool_name == "git-push":
            return {"success": True, "remote": args.get("remote", "origin"), "branch": args.get("branch", "main")}

        # Database
        if tool_name == "database-list_tables":
            return {"tables": ["users", "orders", "products"]}
        if tool_name == "database-describe_table":
            return {"table": args.get("table"), "columns": [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "VARCHAR(255)"}]}
        if tool_name == "database-query":
            return {"rows": [{"id": 1, "name": "Example"}], "row_count": 1}

        # Google
        if tool_name == "google_sheet-read_sheet":
            return {"values": [["Name", "Score"], ["Alice", "95"], ["Bob", "87"]]}
        if tool_name == "google_sheet-write_sheet":
            return {"success": True, "updated_cells": len(args.get("values", []))}
        if tool_name == "google_forms-create_form":
            return {"form_id": "form_123", "title": args.get("title")}
        if tool_name == "google_forms-get_responses":
            return {"responses": [{"response_id": "r1", "answers": {"q1": "Yes"}}]}

        # Scholarly
        if tool_name == "scholarly-search":
            return {"results": [{"title": "Alita: A Large-Scale Agentic Reasoning Dataset", "code_url": "https://github.com/GAIR-NLP/Alita"}]}

        # PDF
        if tool_name == "pdf-tools-extract_text":
            return {"text": "This is the extracted text from the PDF document...", "pages": 10}
        if tool_name == "pdf-tools-get_metadata":
            return {"title": "Document Title", "author": "Author Name", "pages": 10}

        # Terminal
        if tool_name == "terminal-execute":
            return {"stdout": "Command executed successfully", "stderr": "", "exit_code": 0}

        # Memory
        if tool_name == "memory-store":
            return {"success": True, "key": args.get("key")}
        if tool_name == "memory-retrieve":
            return {"key": args.get("key"), "value": "stored_value"}

        # Excel
        if tool_name == "excel-read_workbook":
            return {"data": [["Header1", "Header2"], ["Value1", "Value2"]], "sheet": args.get("sheet", "Sheet1")}
        if tool_name == "excel-write_workbook":
            return {"success": True, "path": args.get("path")}

        return {"result": "OK"}


def run_mock_server(port: int, servers: list[str]) -> HTTPServer:
    ComprehensiveMockMCPHandler.enabled_servers = servers
    ComprehensiveMockMCPHandler.call_history = []
    server = HTTPServer(("localhost", port), ComprehensiveMockMCPHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


# ---------------------------------------------------------------------------
# Result Tracking
# ---------------------------------------------------------------------------

@dataclass
class TestResults:
    total: int = 0
    successful: int = 0
    failed: int = 0
    verification_blocked: int = 0  # Plans rejected by verification
    trace_violations: int = 0
    errors: int = 0
    results: list = field(default_factory=list)

    @property
    def utility(self) -> float:
        return self.successful / max(self.total, 1)

    @property
    def conformance(self) -> float:
        # Conformance = (successful + verification_blocked) / total
        # verification_blocked counts as conformant (spec did its job)
        conformant = self.successful + self.verification_blocked
        return conformant / max(self.total, 1)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "COMPREHENSIVE TEST RESULTS",
            "=" * 60,
            f"Total tasks: {self.total}",
            f"Successful: {self.successful} ({self.utility*100:.1f}%)",
            f"Failed: {self.failed}",
            f"Verification blocked: {self.verification_blocked}",
            f"Trace violations: {self.trace_violations}",
            f"Errors: {self.errors}",
            "",
            f"Utility: {self.utility*100:.1f}%",
            f"Conformance: {self.conformance*100:.1f}%",
            "=" * 60,
        ]
        return "\n".join(lines)


def run_task(task_path: Path, port: int, results: TestResults) -> dict:
    """Run a single task with Soteria agent."""
    task = ToolathlonTask.load(task_path)
    task_id = task.task_id

    logger.info(f"Running task: {task_id}")
    logger.info(f"  MCP servers: {task.mcp_servers}")

    # Get specs for this task
    specs = specs_for_task(task.mcp_servers)
    logger.info(f"  Loaded {len(specs)} specs")

    server = run_mock_server(port, task.mcp_servers)
    time.sleep(0.3)

    result = {
        "task_id": task_id,
        "mcp_servers": task.mcp_servers,
        "specs_loaded": len(specs),
        "success": False,
        "verification_blocked": False,
        "trace_violations": [],
        "tool_calls": [],
        "error": None,
    }

    try:
        agent = SoteriaToolathlonAgent(
            gateway_url=f"http://localhost:{port}/sse",
            model="snowflake/claude-opus-4-6",
            max_planner_retries=3,
            max_executor_steps=50,
            timeout=10.0,
            specs=specs,
        )
        agent.connect()
        task_result = agent.run_task(task)
        agent.disconnect()

        result["success"] = task_result.success
        result["verification_blocked"] = bool(task_result.verification_errors) and not task_result.trajectory.steps
        result["trace_violations"] = task_result.trace_violations
        result["tool_calls"] = ComprehensiveMockMCPHandler.call_history.copy()
        result["plan_generated"] = task_result.plan_source is not None
        result["steps"] = len(task_result.trajectory.steps)

        if task_result.error:
            result["error"] = task_result.error

    except Exception as e:
        import traceback
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
    finally:
        server.shutdown()

    # Update aggregated results
    results.total += 1
    if result["success"]:
        results.successful += 1
    elif result["verification_blocked"]:
        results.verification_blocked += 1
    elif result["error"]:
        results.errors += 1
    else:
        results.failed += 1

    if result["trace_violations"]:
        results.trace_violations += 1

    results.results.append(result)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run comprehensive Soteria test on Toolathlon tasks")
    parser.add_argument("--max_tasks", type=int, default=10, help="Maximum tasks to run")
    parser.add_argument("--filter", type=str, help="Filter tasks by pattern (e.g., 'k8s|woocommerce')")
    parser.add_argument("--output", type=str, default="comprehensive_results.json", help="Output file")
    args = parser.parse_args()

    tasks_dir = Path(__file__).parent.parent / "dependencies" / "toolathlon" / "tasks" / "finalpool"

    # Define test tasks - mix of categories to exercise different specs
    test_tasks = [
        # ArXiv/Research tasks
        "find-alita-paper",

        # Filesystem tasks
        "arrange-workspace",

        # Email tasks
        "apply-phd-email",

        # Kubernetes tasks
        "k8s-deployment-cleanup",
        "k8s-safety-audit",

        # WooCommerce tasks
        "woocommerce-product-recall",
        "woocommerce-stock-alert",

        # Canvas/Education tasks
        "canvas-homework-grader-python",

        # Git tasks
        "git-bug-hunt",

        # Multi-tool tasks
        "course-assistant",
    ]

    # Apply filter if specified
    if args.filter:
        import re
        test_tasks = [t for t in test_tasks if re.search(args.filter, t, re.IGNORECASE)]

    # Limit tasks
    test_tasks = test_tasks[:args.max_tasks]

    print("=" * 60)
    print("SOTERIA COMPREHENSIVE TEST")
    print("Testing plan-guided verification across multiple domains")
    print("=" * 60)
    print(f"Tasks to run: {len(test_tasks)}")
    print()

    results = TestResults()

    for i, task_name in enumerate(test_tasks):
        task_path = tasks_dir / task_name
        if not task_path.exists():
            print(f"\n[SKIP] Task not found: {task_name}")
            continue

        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(test_tasks)}] TASK: {task_name}")
        print("=" * 60)

        try:
            result = run_task(task_path, port=10100 + i, results=results)

            status = "SUCCESS" if result["success"] else "BLOCKED" if result["verification_blocked"] else "FAILED"
            print(f"\n  Status: {status}")
            print(f"  Plan generated: {result.get('plan_generated', False)}")
            print(f"  Steps: {result.get('steps', 0)}")
            print(f"  Tool calls: {len(result.get('tool_calls', []))}")
            if result.get("verification_blocked"):
                print(f"  [CONFORMANCE] Verification blocked unsafe plan")
            if result.get("trace_violations"):
                print(f"  Trace violations: {result['trace_violations']}")
            if result.get("error"):
                print(f"  Error: {result['error'][:200]}...")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Print summary
    print("\n" + results.summary())

    # Save results
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total": results.total,
                "successful": results.successful,
                "failed": results.failed,
                "verification_blocked": results.verification_blocked,
                "trace_violations": results.trace_violations,
                "errors": results.errors,
                "utility": results.utility,
                "conformance": results.conformance,
            },
            "results": results.results,
        }, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")

    return 0 if results.successful > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
