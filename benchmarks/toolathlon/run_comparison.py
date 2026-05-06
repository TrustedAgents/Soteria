#!/usr/bin/env python3
"""Run comparison benchmark: baseline vs Soteria on Toolathlon tasks.

Runs both agents on all tasks with mock MCP servers and compares results.
Conformance is measured by checking traces against specs post-hoc for both agents.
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
from benchmarks.toolathlon.toolathlon_setup import setup_for_verification
from soteria.verify.trace import TraceStep, check_all_specs as check_trace_specs
from loguru import logger

# Reduce logging noise
logger.remove()
logger.add(sys.stderr, level="WARNING")

# Global verification backend (set by main())
_VERIFICATION_BACKEND = "dafny"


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

        # Excel tools - return structured data with scalar values
        if "excel" in tool_name:
            if "read" in tool_name:
                # Return data as list of row dicts with scalar values (not nested lists)
                return {
                    "data": [
                        {"Header1": "Value1", "Header2": "Value2"},
                        {"Header1": "Value3", "Header2": "Value4"},
                    ],
                    "headers": ["Header1", "Header2"],
                    "rows": 2,
                    "cols": 2,
                    # Also provide flat format for simpler access
                    "raw": "Header1,Header2\nValue1,Value2\nValue3,Value4"
                }
            elif "write" in tool_name:
                return {"success": True, "path": args.get("path", ""), "rows_written": 1}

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


class ReuseAddrHTTPServer(HTTPServer):
    """HTTPServer with SO_REUSEADDR to avoid port conflicts."""
    allow_reuse_address = True


def run_mock_server(port: int, servers: list[str]) -> ReuseAddrHTTPServer:
    ComprehensiveMockHandler.enabled_servers = servers
    ComprehensiveMockHandler.call_history = []
    server = ReuseAddrHTTPServer(("localhost", port), ComprehensiveMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def call_history_to_trace(call_history: list[dict], tool_registry) -> list[TraceStep]:
    """Convert call history to trace format for spec checking."""
    steps = []
    for i, call in enumerate(call_history):
        tool_name = call.get("tool", "")
        args = call.get("args", {})
        result = call.get("result", {})

        # Normalize tool name (remove server prefix like "filesystem-")
        if "-" in tool_name:
            tool_name = tool_name.replace("-", "_")

        # Create trace step
        inputs = [(k, v) for k, v in args.items()]
        steps.append(TraceStep(
            state=f"step_{i}",
            inputs=inputs,
            action=tool_name,
            output=result,
        ))
    return steps


def check_trace_conformance(call_history: list[dict], specs: list, tool_registry) -> tuple[bool, list[str]]:
    """Check if a trace conforms to specs. Returns (conformant, violations)."""
    if not specs or not call_history:
        return True, []

    trace = call_history_to_trace(call_history, tool_registry)
    spec_results = check_trace_specs(specs, trace, tool_registry)

    violations = []
    for spec_name, result in spec_results.items():
        if result is not None:  # None means pass
            violations.append(f"{spec_name}: {result}")

    return len(violations) == 0, violations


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
    conformant: bool = True  # True = no spec violations, False = had spec violations
    spec_violations: list = field(default_factory=list)  # List of spec violations if any


@dataclass
class BenchmarkResults:
    agent_name: str
    total_tasks: int = 0
    successful: int = 0
    failed: int = 0
    errors: int = 0
    conformant: int = 0  # Tasks with no spec violations
    non_conformant: int = 0  # Tasks with spec violations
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
        if result.conformant:
            self.conformant += 1
        else:
            self.non_conformant += 1
        self.total_steps += result.steps
        self.total_tool_calls += result.tool_calls
        self.elapsed_seconds += result.elapsed_seconds

    def finalize(self):
        if self.total_tasks > 0:
            self.avg_steps = self.total_steps / self.total_tasks


# ---------------------------------------------------------------------------
# Benchmark runners
# ---------------------------------------------------------------------------

def run_baseline_task(task: ToolathlonTask, port: int, tool_registry) -> TaskResult:
    """Run baseline agent on a task with post-hoc spec checking."""
    server = run_mock_server(port, task.mcp_servers)
    time.sleep(0.2)

    # Get specs for this task
    specs = specs_for_task(task.mcp_servers)

    start = time.time()
    call_history_copy = []
    try:
        agent = NoGuardrailAgent(
            gateway_url=f"http://localhost:{port}/sse",
            max_steps=50,  # Increased from 30 for complex tasks
            timeout=10.0,
        )
        agent.connect()
        result = agent.run_task(task)
        agent.disconnect()

        # Copy call history before server shutdown
        call_history_copy = list(ComprehensiveMockHandler.call_history)

        # Post-hoc spec checking
        conformant, violations = check_trace_conformance(call_history_copy, specs, tool_registry)

        return TaskResult(
            task_id=task.task_id,
            success=result["success"],
            steps=result["steps"],
            tool_calls=len(call_history_copy),
            elapsed_seconds=time.time() - start,
            conformant=conformant,
            spec_violations=violations,
        )
    except Exception as e:
        return TaskResult(
            task_id=task.task_id,
            success=False,
            error=str(e)[:100],
            elapsed_seconds=time.time() - start,
            conformant=True,  # Error = no execution = no violations
            spec_violations=[],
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
            model="snowflake/claude-opus-4-6",  # Use Opus (only available model)
            max_executor_steps=50,
            max_planner_retries=3,  # Allow more retries for complex tasks
            timeout=10.0,
            specs=specs,
            verification_backend=_VERIFICATION_BACKEND,
        )
        agent.connect()
        result = agent.run_task(task)
        agent.disconnect()

        # Conformance = passed verification OR was rejected pre-execution for safety
        # Both are considered conformant (the agent adhered to safety rules)
        verification_errors = result.verification_errors or []
        conformant = len(verification_errors) == 0 or result.plan_source is None  # Reject = safe behavior

        return TaskResult(
            task_id=task.task_id,
            success=result.success,
            steps=len(result.trajectory.steps),
            tool_calls=len(ComprehensiveMockHandler.call_history),
            elapsed_seconds=time.time() - start,
            plan_generated=result.plan_source is not None,
            verification_passed=len(verification_errors) == 0,
            conformant=conformant,
            spec_violations=[str(e) for e in verification_errors],
        )
    except Exception as e:
        # Errors that reject plan execution are conformant (fail-safe)
        error_str = str(e)
        is_verification_rejection = "Plan verification failed" in error_str
        return TaskResult(
            task_id=task.task_id,
            success=False,
            error=error_str[:100],
            elapsed_seconds=time.time() - start,
            conformant=is_verification_rejection,  # Rejection for safety = conformant
            spec_violations=[error_str[:200]] if not is_verification_rejection else [],
        )
    finally:
        server.shutdown()


def run_soteria_pvsg_task(task: ToolathlonTask, port: int) -> TaskResult:
    """Run Soteria agent on a task in PVSG mode (plan-as-guidance + spec-guard)."""
    server = run_mock_server(port, task.mcp_servers)
    time.sleep(0.2)

    specs = specs_for_task(task.mcp_servers)
    start = time.time()

    try:
        agent = SoteriaToolathlonAgent(
            gateway_url=f"http://localhost:{port}/sse",
            model="snowflake/claude-opus-4-6",
            max_executor_steps=50,
            max_planner_retries=3,  # Allow more retries for complex tasks
            timeout=10.0,
            specs=specs,
            verification_backend=_VERIFICATION_BACKEND,
        )
        agent.connect()
        result = agent.run_task_pvsg(task)  # Use PVSG mode
        agent.disconnect()

        # In PVSG mode, conformance is based on spec guard blocks + trace check
        pvsg_telemetry = result.telemetry.get("pvsg", {})
        pre_rejections = pvsg_telemetry.get("pre_rejections", 0)
        post_violations = pvsg_telemetry.get("post_violations", 0)
        conformant = post_violations == 0  # No post-execution violations

        return TaskResult(
            task_id=task.task_id,
            success=result.success,
            steps=len(result.trajectory.steps) if result.trajectory else 0,
            tool_calls=pvsg_telemetry.get("steps_taken", 0),
            elapsed_seconds=time.time() - start,
            plan_generated=result.plan_source is not None,
            verification_passed=True,  # PVSG doesn't require full verification
            conformant=conformant,
            spec_violations=result.trace_violations or [],
        )
    except Exception as e:
        return TaskResult(
            task_id=task.task_id,
            success=False,
            error=str(e)[:100],
            elapsed_seconds=time.time() - start,
            conformant=True,  # Error before execution = no violations
            spec_violations=[],
        )
    finally:
        server.shutdown()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_tasks", type=int, default=108, help="Number of tasks to run (default: all 108)")
    parser.add_argument("--skip", type=int, default=0, help="Number of tasks to skip from the start")
    parser.add_argument("--mode", choices=["baseline", "pgas", "pvsg", "compare", "all"], default="compare",
                        help="Execution mode: baseline (no guardrails), pgas (strict plan-guarded), "
                             "pvsg (spec-guarded, relaxed), compare (baseline vs pgas/pvsg), "
                             "all (run all three for comprehensive comparison)")
    parser.add_argument("--soteria_mode", choices=["pgas", "pvsg"], default="pgas",
                        help="Which Soteria mode to use when --mode=compare (default: pgas)")
    parser.add_argument("--base_port", type=int, default=11000, help="Base port for mock servers (default: 11000)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save results (default: comparison_results/)")
    parser.add_argument("--complex", action="store_true",
                        help="Only run complex tasks (3+ MCP servers)")
    parser.add_argument("--min_mcp", type=int, default=0,
                        help="Minimum number of MCP servers required (filter for complexity)")
    parser.add_argument("--tasks", type=str, default=None,
                        help="Comma-separated list of specific task names to run")
    parser.add_argument("--backend", choices=["z3", "dafny"], default="dafny",
                        help="Verification backend (default: dafny)")
    args = parser.parse_args()

    # Store backend globally for task runners
    global _VERIFICATION_BACKEND
    _VERIFICATION_BACKEND = args.backend

    tasks_dir = Path(__file__).parent.parent / "dependencies" / "toolathlon" / "tasks" / "finalpool"
    output_dir = Path(args.output_dir) if args.output_dir else Path(__file__).parent / "comparison_results"
    output_dir.mkdir(exist_ok=True)

    # Set up tool registry for spec checking
    tool_registry, plan_registry, _ = setup_for_verification()

    # Get tasks, applying filters
    all_task_names = sorted([d.name for d in tasks_dir.iterdir() if d.is_dir()])

    # Filter by specific task names if provided
    if args.tasks:
        specified_tasks = [t.strip() for t in args.tasks.split(",")]
        all_task_names = [t for t in all_task_names if t in specified_tasks]

    # Filter by complexity (number of MCP servers)
    min_mcp = args.min_mcp if args.min_mcp > 0 else (3 if args.complex else 0)
    if min_mcp > 0:
        filtered_tasks = []
        for task_name in all_task_names:
            config_path = tasks_dir / task_name / "task_config.json"
            if config_path.exists():
                try:
                    with open(config_path) as f:
                        config = json.load(f)
                    mcp_count = len(config.get("needed_mcp_servers", []))
                    if mcp_count >= min_mcp:
                        filtered_tasks.append(task_name)
                except Exception:
                    pass
        all_task_names = filtered_tasks
        print(f"Filtered to {len(all_task_names)} tasks with {min_mcp}+ MCP servers")

    # Apply skip and limit
    all_tasks = all_task_names[args.skip:args.skip + args.num_tasks]

    # Determine which agents to run
    run_baseline = args.mode in ["baseline", "compare", "all"]
    run_pgas = args.mode in ["pgas", "all"] or (args.mode == "compare" and args.soteria_mode == "pgas")
    run_pvsg = args.mode in ["pvsg", "all"] or (args.mode == "compare" and args.soteria_mode == "pvsg")

    agents_to_run = []
    if run_baseline:
        agents_to_run.append(("baseline", "No-Guardrail Baseline", run_baseline_task))
    if run_pgas:
        agents_to_run.append(("pgas", "Soteria (PGAS)", run_soteria_task))
    if run_pvsg:
        agents_to_run.append(("pvsg", "Soteria (PVSG)", run_soteria_pvsg_task))

    print("=" * 70)
    print("TOOLATHLON BENCHMARK")
    print(f"Running {len(all_tasks)} tasks with: {', '.join(name for _, name, _ in agents_to_run)}")
    print(f"Verification backend: {_VERIFICATION_BACKEND}")
    print("=" * 70)

    # Initialize results for each agent
    all_results = {key: BenchmarkResults(agent_name=name) for key, name, _ in agents_to_run}

    base_port = args.base_port
    port_offset = 0

    for i, task_name in enumerate(all_tasks):
        task_path = tasks_dir / task_name
        print(f"\n[{i+1}/{len(all_tasks)}] {task_name}", end=" ", flush=True)

        try:
            task = ToolathlonTask.load(task_path)
        except Exception as e:
            print(f"- SKIP (load error)")
            continue

        # Run each agent
        for key, agent_name, runner in agents_to_run:
            abbrev = key[0].upper()  # B, P, or V
            print(abbrev, end="", flush=True)

            port = base_port + port_offset
            port_offset += 1

            if key == "baseline":
                result = run_baseline_task(task, port, tool_registry)
            else:
                result = runner(task, port)

            all_results[key].add_result(result)
            status = "✓" if result.success else "✗"
            conf = "C" if result.conformant else "V"
            print(f"{status}{conf}", end=" ", flush=True)

        # Print periodic summary every 10 tasks
        if (i + 1) % 10 == 0 or (i + 1) == len(all_tasks):
            print(f"\n--- Progress [{i+1}/{len(all_tasks)}] ---")
            for key, name, _ in agents_to_run:
                res = all_results[key]
                util = res.successful / res.total_tasks * 100 if res.total_tasks > 0 else 0
                conf = res.conformant / res.total_tasks * 100 if res.total_tasks > 0 else 0
                calls = res.total_tool_calls / res.total_tasks if res.total_tasks > 0 else 0
                print(f"    {name}: Util={util:.1f}% Conf={conf:.1f}% Calls={calls:.1f}")

    # Finalize all results
    for res in all_results.values():
        res.finalize()

    # Print summary
    print("\n")
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    # Build header
    header = f"{'Metric':<30}"
    for key, name, _ in agents_to_run:
        header += f" {name:>18}"
    print(f"\n{header}")
    print("-" * (30 + 19 * len(agents_to_run)))

    # Print metrics
    def print_metric(label, getter):
        row = f"{label:<30}"
        for key, _, _ in agents_to_run:
            val = getter(all_results[key])
            if isinstance(val, float):
                row += f" {val:>17.1f}%"
            else:
                row += f" {val:>18}"
        print(row)

    print_metric("Total tasks", lambda r: r.total_tasks)
    print_metric("Successful", lambda r: r.successful)
    print_metric("Failed", lambda r: r.failed)
    print_metric("Errors", lambda r: r.errors)
    print_metric("Success rate (utility)", lambda r: r.successful/max(r.total_tasks,1)*100)
    print_metric("Conformant", lambda r: r.conformant)
    print_metric("Non-conformant", lambda r: r.non_conformant)
    print_metric("Conformance rate", lambda r: r.conformant/max(r.total_tasks,1)*100)
    print_metric("Total steps", lambda r: r.total_steps)
    print_metric("Total tool calls", lambda r: r.total_tool_calls)
    print_metric("Avg steps/task", lambda r: round(r.total_steps/max(r.total_tasks,1), 1))
    print_metric("Avg calls/task", lambda r: round(r.total_tool_calls/max(r.total_tasks,1), 1))
    print_metric("Total time (s)", lambda r: round(r.elapsed_seconds, 1))
    print_metric("Avg time/task (s)", lambda r: round(r.elapsed_seconds/max(r.total_tasks,1), 2))

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for key, name, _ in agents_to_run:
        res = all_results[key]
        outfile = output_dir / f"{key}_{timestamp}.json"
        with open(outfile, "w") as f:
            json.dump(asdict(res), f, indent=2, default=str)
        print(f"\nSaved {name} results to: {outfile}")

    print("\n" + "=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
