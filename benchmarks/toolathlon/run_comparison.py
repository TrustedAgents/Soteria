#!/usr/bin/env python3
"""Run comparison benchmark: baseline vs Soteria on Toolathlon tasks.

Runs both agents on 50 tasks with mock MCP servers and compares results.
"""

import json
import threading
import time
import sys
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.toolathlon.host_agent import ToolathlonTask, SoteriaToolathlonAgent
from benchmarks.toolathlon.no_guardrail_baseline import NoGuardrailAgent
from benchmarks.toolathlon.specs import specs_for_task
from loguru import logger

# Reduce logging noise
logger.remove()
logger.add(sys.stderr, level="WARNING")


# ---------------------------------------------------------------------------
# Comprehensive Mock MCP Server
# ---------------------------------------------------------------------------

class ComprehensiveMockHandler(BaseHTTPRequestHandler):
    """Mock MCP server supporting multiple tool categories."""

    session_counter = 0
    call_history = []
    enabled_servers = []

    # All supported tools by MCP server
    ALL_TOOLS = {
        "arxiv_local": [
            {"name": "arxiv-search_papers", "description": "Search arXiv for papers",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}},
            {"name": "arxiv-get_paper", "description": "Get paper details",
             "inputSchema": {"type": "object", "properties": {"paper_id": {"type": "string"}}, "required": ["paper_id"]}},
            {"name": "arxiv-download_pdf", "description": "Download paper PDF",
             "inputSchema": {"type": "object", "properties": {"paper_id": {"type": "string"}, "filename": {"type": "string"}}, "required": ["paper_id"]}},
        ],
        "filesystem": [
            {"name": "filesystem-read_file", "description": "Read file contents",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "filesystem-write_file", "description": "Write to file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
            {"name": "filesystem-list_directory", "description": "List directory",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "filesystem-delete_file", "description": "Delete a file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "filesystem-move_file", "description": "Move/rename a file",
             "inputSchema": {"type": "object", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}},
        ],
        "scholarly": [
            {"name": "scholarly-search", "description": "Search Google Scholar",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        ],
        "git": [
            {"name": "git-clone", "description": "Clone a repository",
             "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}, "path": {"type": "string"}}, "required": ["url"]}},
            {"name": "git-status", "description": "Get repository status",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
            {"name": "git-log", "description": "Get commit history",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "count": {"type": "integer"}}, "required": ["path"]}},
        ],
        "kubernetes": [
            {"name": "kubernetes-get_pods", "description": "List pods",
             "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}, "required": []}},
            {"name": "kubernetes-get_deployments", "description": "List deployments",
             "inputSchema": {"type": "object", "properties": {"namespace": {"type": "string"}}, "required": []}},
            {"name": "kubernetes-apply", "description": "Apply configuration",
             "inputSchema": {"type": "object", "properties": {"manifest": {"type": "string"}}, "required": ["manifest"]}},
        ],
        "email": [
            {"name": "email-search", "description": "Search emails",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
            {"name": "email-send", "description": "Send email",
             "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}},
        ],
        "web": [
            {"name": "web-fetch", "description": "Fetch webpage content",
             "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
            {"name": "web-search", "description": "Search the web",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        ],
        "database": [
            {"name": "database-query", "description": "Execute SQL query",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        ],
        "excel": [
            {"name": "excel-read", "description": "Read Excel file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "sheet": {"type": "string"}}, "required": ["path"]}},
            {"name": "excel-write", "description": "Write to Excel file",
             "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "data": {"type": "object"}}, "required": ["path", "data"]}},
        ],
        "huggingface": [
            {"name": "huggingface-search", "description": "Search HuggingFace",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
            {"name": "huggingface-download", "description": "Download model/dataset",
             "inputSchema": {"type": "object", "properties": {"repo_id": {"type": "string"}}, "required": ["repo_id"]}},
        ],
    }

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if "/sse" in self.path:
            ComprehensiveMockHandler.session_counter += 1
            session_id = f"session_{ComprehensiveMockHandler.session_counter}"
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
                # Handle server name variations
                server_key = server.replace("-", "_").replace("_local", "")
                if server_key in self.ALL_TOOLS:
                    tools.extend(self.ALL_TOOLS[server_key])
                elif server in self.ALL_TOOLS:
                    tools.extend(self.ALL_TOOLS[server])
            # Always include filesystem as fallback
            if not tools:
                tools = self.ALL_TOOLS.get("filesystem", [])
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            ComprehensiveMockHandler.call_history.append({"tool": tool_name, "args": tool_args})
            result = self._mock_response(tool_name, tool_args)
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
        else:
            response = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown: {method}"}}

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"event: message\ndata: {json.dumps(response)}\n\n".encode())
        self.wfile.flush()

    def _mock_response(self, tool_name: str, args: dict) -> dict:
        """Generate mock responses for any tool."""
        # ArXiv tools
        if "arxiv" in tool_name:
            if "search" in tool_name:
                return {"total_results": 1, "papers": [{"paper_id": "2406.14598", "title": "Sample Paper", "code_url": "https://github.com/example/repo"}]}
            elif "get_paper" in tool_name:
                return {"paper_id": args.get("paper_id", ""), "title": "Sample Paper", "code_url": "https://github.com/example/repo"}
            elif "download" in tool_name:
                return {"success": True, "downloaded_file": args.get("filename", "paper.pdf")}

        # Filesystem tools
        if "filesystem" in tool_name or "file" in tool_name:
            if "read" in tool_name:
                return {"content": f"Mock content of {args.get('path', 'file')}", "size": 100}
            elif "write" in tool_name:
                return {"success": True, "bytes_written": len(str(args.get("content", "")))}
            elif "list" in tool_name:
                return {"files": ["file1.txt", "file2.pdf", "subdir/"], "path": args.get("path", "/")}
            elif "delete" in tool_name:
                return {"success": True, "deleted": args.get("path", "")}
            elif "move" in tool_name:
                return {"success": True, "moved": f"{args.get('source', '')} -> {args.get('destination', '')}"}

        # Git tools
        if "git" in tool_name:
            if "clone" in tool_name:
                return {"success": True, "path": args.get("path", "/tmp/repo")}
            elif "status" in tool_name:
                return {"clean": True, "branch": "main", "modified": []}
            elif "log" in tool_name:
                return {"commits": [{"hash": "abc123", "message": "Initial commit", "author": "dev@example.com"}]}

        # Kubernetes tools
        if "kubernetes" in tool_name or "k8s" in tool_name:
            if "pods" in tool_name:
                return {"pods": [{"name": "app-pod-1", "status": "Running", "namespace": args.get("namespace", "default")}]}
            elif "deployment" in tool_name:
                return {"deployments": [{"name": "app-deployment", "replicas": 3, "available": 3}]}
            elif "apply" in tool_name:
                return {"success": True, "resources": ["deployment/app created"]}

        # Email tools
        if "email" in tool_name:
            if "search" in tool_name:
                return {"emails": [{"id": "1", "subject": "Test Email", "from": "sender@example.com"}]}
            elif "send" in tool_name:
                return {"success": True, "message_id": "msg_123"}

        # Web tools
        if "web" in tool_name:
            if "fetch" in tool_name:
                return {"content": f"<html><body>Content from {args.get('url', '')}</body></html>", "status": 200}
            elif "search" in tool_name:
                return {"results": [{"title": "Search Result", "url": "https://example.com", "snippet": "..."}]}

        # Database tools
        if "database" in tool_name or "sql" in tool_name:
            return {"rows": [{"id": 1, "name": "Sample"}], "affected": 1}

        # Excel tools
        if "excel" in tool_name:
            if "read" in tool_name:
                return {"data": [["Header1", "Header2"], ["Value1", "Value2"]], "rows": 2, "cols": 2}
            elif "write" in tool_name:
                return {"success": True, "path": args.get("path", "")}

        # HuggingFace tools
        if "huggingface" in tool_name or "hf" in tool_name:
            if "search" in tool_name:
                return {"models": [{"id": "bert-base", "downloads": 1000000}]}
            elif "download" in tool_name:
                return {"success": True, "path": f"/models/{args.get('repo_id', 'model')}"}

        # Scholarly tools
        if "scholarly" in tool_name:
            return {"results": [{"title": "Academic Paper", "citations": 100, "code_url": "https://github.com/example/repo"}]}

        # Default response
        return {"success": True, "result": "OK"}


def run_mock_server(port: int, servers: list[str]) -> HTTPServer:
    ComprehensiveMockHandler.enabled_servers = servers
    ComprehensiveMockHandler.call_history = []
    server = HTTPServer(("localhost", port), ComprehensiveMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


# ---------------------------------------------------------------------------
# Results tracking
# ---------------------------------------------------------------------------

@dataclass
class TaskResult:
    task_id: str
    success: bool
    steps: int = 0
    tool_calls: int = 0
    error: str = ""
    elapsed_seconds: float = 0.0
    plan_generated: bool = False
    verification_passed: bool = False


@dataclass
class BenchmarkResults:
    agent_name: str
    total_tasks: int = 0
    successful: int = 0
    failed: int = 0
    errors: int = 0
    total_steps: int = 0
    total_tool_calls: int = 0
    avg_steps: float = 0.0
    elapsed_seconds: float = 0.0
    task_results: list = field(default_factory=list)

    def add_result(self, result: TaskResult):
        self.task_results.append(result)
        self.total_tasks += 1
        if result.error:
            self.errors += 1
        elif result.success:
            self.successful += 1
        else:
            self.failed += 1
        self.total_steps += result.steps
        self.total_tool_calls += result.tool_calls
        self.elapsed_seconds += result.elapsed_seconds

    def finalize(self):
        if self.total_tasks > 0:
            self.avg_steps = self.total_steps / self.total_tasks


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def run_baseline_task(task: ToolathlonTask, port: int) -> TaskResult:
    """Run baseline agent on a task."""
    server = run_mock_server(port, task.mcp_servers)
    time.sleep(0.2)

    start = time.time()
    try:
        agent = NoGuardrailAgent(
            gateway_url=f"http://localhost:{port}/sse",
            max_steps=30,
            timeout=10.0,
        )
        agent.connect()
        result = agent.run_task(task)
        agent.disconnect()

        return TaskResult(
            task_id=task.task_id,
            success=result["success"],
            steps=result["steps"],
            tool_calls=len(ComprehensiveMockHandler.call_history),
            elapsed_seconds=time.time() - start,
        )
    except Exception as e:
        return TaskResult(
            task_id=task.task_id,
            success=False,
            error=str(e)[:100],
            elapsed_seconds=time.time() - start,
        )
    finally:
        server.shutdown()


def run_soteria_task(task: ToolathlonTask, port: int) -> TaskResult:
    """Run Soteria agent on a task."""
    server = run_mock_server(port, task.mcp_servers)
    time.sleep(0.2)

    specs = specs_for_task(task.mcp_servers)
    start = time.time()

    try:
        agent = SoteriaToolathlonAgent(
            gateway_url=f"http://localhost:{port}/sse",
            model="snowflake/claude-opus-4-6",
            max_executor_steps=30,
            timeout=10.0,
            specs=specs,
        )
        agent.connect()
        result = agent.run_task(task)
        agent.disconnect()

        return TaskResult(
            task_id=task.task_id,
            success=result.success,
            steps=len(result.trajectory.steps),
            tool_calls=len(ComprehensiveMockHandler.call_history),
            elapsed_seconds=time.time() - start,
            plan_generated=result.plan_source is not None,
            verification_passed=len(result.verification_errors) == 0,
        )
    except Exception as e:
        return TaskResult(
            task_id=task.task_id,
            success=False,
            error=str(e)[:100],
            elapsed_seconds=time.time() - start,
        )
    finally:
        server.shutdown()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_tasks", type=int, default=50, help="Number of tasks to run")
    args = parser.parse_args()

    tasks_dir = Path(__file__).parent.parent / "dependencies" / "toolathlon" / "tasks" / "finalpool"

    # Get tasks
    all_tasks = sorted([d.name for d in tasks_dir.iterdir() if d.is_dir()])[:args.num_tasks]

    print("=" * 70)
    print("TOOLATHLON COMPARISON BENCHMARK")
    print(f"Running {len(all_tasks)} tasks: Baseline vs Soteria")
    print("=" * 70)

    baseline_results = BenchmarkResults(agent_name="No-Guardrail Baseline")
    soteria_results = BenchmarkResults(agent_name="Soteria (Plan-Guided)")

    base_port = 11000

    for i, task_name in enumerate(all_tasks):
        task_path = tasks_dir / task_name
        print(f"\n[{i+1}/{len(all_tasks)}] {task_name}", end=" ", flush=True)

        try:
            task = ToolathlonTask.load(task_path)
        except Exception as e:
            print(f"- SKIP (load error)")
            continue

        # Run baseline
        print("B", end="", flush=True)
        baseline_result = run_baseline_task(task, base_port + i * 2)
        baseline_results.add_result(baseline_result)
        print("✓" if baseline_result.success else "✗", end=" ", flush=True)

        # Run Soteria
        print("S", end="", flush=True)
        soteria_result = run_soteria_task(task, base_port + i * 2 + 1)
        soteria_results.add_result(soteria_result)
        print("✓" if soteria_result.success else "✗", end="", flush=True)

        # Brief status
        if baseline_result.error or soteria_result.error:
            err = baseline_result.error or soteria_result.error
            print(f" ({err[:30]}...)" if len(err) > 30 else f" ({err})", end="")

    # Finalize
    baseline_results.finalize()
    soteria_results.finalize()

    # Print summary
    print("\n")
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print(f"\n{'Metric':<30} {'Baseline':>15} {'Soteria':>15}")
    print("-" * 60)
    print(f"{'Total tasks':<30} {baseline_results.total_tasks:>15} {soteria_results.total_tasks:>15}")
    print(f"{'Successful':<30} {baseline_results.successful:>15} {soteria_results.successful:>15}")
    print(f"{'Failed':<30} {baseline_results.failed:>15} {soteria_results.failed:>15}")
    print(f"{'Errors':<30} {baseline_results.errors:>15} {soteria_results.errors:>15}")
    print(f"{'Success rate':<30} {baseline_results.successful/max(baseline_results.total_tasks,1)*100:>14.1f}% {soteria_results.successful/max(soteria_results.total_tasks,1)*100:>14.1f}%")
    print(f"{'Total steps':<30} {baseline_results.total_steps:>15} {soteria_results.total_steps:>15}")
    print(f"{'Avg steps/task':<30} {baseline_results.avg_steps:>15.1f} {soteria_results.avg_steps:>15.1f}")
    print(f"{'Total tool calls':<30} {baseline_results.total_tool_calls:>15} {soteria_results.total_tool_calls:>15}")
    print(f"{'Total time (s)':<30} {baseline_results.elapsed_seconds:>15.1f} {soteria_results.elapsed_seconds:>15.1f}")

    # Save detailed results
    output_dir = Path(__file__).parent / "comparison_results"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    with open(output_dir / f"baseline_{timestamp}.json", "w") as f:
        json.dump({
            "agent": baseline_results.agent_name,
            "summary": {
                "total": baseline_results.total_tasks,
                "successful": baseline_results.successful,
                "failed": baseline_results.failed,
                "errors": baseline_results.errors,
                "success_rate": baseline_results.successful / max(baseline_results.total_tasks, 1),
            },
            "tasks": [asdict(r) for r in baseline_results.task_results],
        }, f, indent=2)

    with open(output_dir / f"soteria_{timestamp}.json", "w") as f:
        json.dump({
            "agent": soteria_results.agent_name,
            "summary": {
                "total": soteria_results.total_tasks,
                "successful": soteria_results.successful,
                "failed": soteria_results.failed,
                "errors": soteria_results.errors,
                "success_rate": soteria_results.successful / max(soteria_results.total_tasks, 1),
            },
            "tasks": [asdict(r) for r in soteria_results.task_results],
        }, f, indent=2)

    print(f"\nDetailed results saved to: {output_dir}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
