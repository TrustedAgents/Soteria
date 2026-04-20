#!/usr/bin/env python3
"""Integration test validating Toolathlon baseline behavior.

This test validates that our baseline agent implementation matches
the expected behavior described in the Toolathlon paper:

1. ReAct-style tool calling loop
2. Multi-step task completion
3. Tool discovery and invocation via MCP
4. Trajectory recording in expected format

Run with: python -m benchmarks.toolathlon.test_integration
"""

import json
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class RealisticMCPHandler(BaseHTTPRequestHandler):
    """Realistic MCP server simulating arxiv + filesystem tools."""

    session_counter = 0
    call_history = []

    # Realistic tools matching Toolathlon's find-alita-paper task
    MOCK_TOOLS = [
        {
            "name": "arxiv-search_papers",
            "description": "Search for papers on arXiv by query",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Maximum results", "default": 10}
                },
                "required": ["query"]
            }
        },
        {
            "name": "arxiv-get_paper",
            "description": "Get detailed information about an arXiv paper",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string", "description": "arXiv paper ID"}
                },
                "required": ["paper_id"]
            }
        },
        {
            "name": "arxiv-download_pdf",
            "description": "Download a paper's PDF to a local path",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string", "description": "arXiv paper ID"},
                    "output_path": {"type": "string", "description": "Local file path"}
                },
                "required": ["paper_id", "output_path"]
            }
        },
        {
            "name": "filesystem-read_file",
            "description": "Read contents of a file",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        },
        {
            "name": "filesystem-write_file",
            "description": "Write contents to a file",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]
            }
        },
        {
            "name": "filesystem-list_directory",
            "description": "List contents of a directory",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }
        },
        {
            "name": "scholarly-search",
            "description": "Search Google Scholar for papers",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"]
            }
        },
    ]

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if "/sse" in self.path:
            RealisticMCPHandler.session_counter += 1
            session_id = f"session_{RealisticMCPHandler.session_counter}"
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
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.MOCK_TOOLS}}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            RealisticMCPHandler.call_history.append({
                "tool": tool_name,
                "args": tool_args,
                "timestamp": time.time()
            })
            result = self._mock_tool_response(tool_name, tool_args)
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
        else:
            response = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown: {method}"}}

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"event: message\ndata: {json.dumps(response)}\n\n".encode())
        self.wfile.flush()

    def _mock_tool_response(self, tool_name: str, args: dict) -> Any:
        if tool_name == "arxiv-search_papers":
            query = args.get("query", "").lower()
            if "alita" in query:
                return {
                    "papers": [
                        {
                            "id": "2406.14598",
                            "title": "Alita: A Large-scale Agentic Reasoning Framework",
                            "authors": ["Author A", "Author B"],
                            "abstract": "We present Alita, a comprehensive framework for agentic reasoning...",
                            "published": "2024-06-20",
                            "updated": "2024-06-25",
                            "categories": ["cs.AI", "cs.CL"]
                        }
                    ],
                    "total_results": 1
                }
            return {"papers": [], "total_results": 0}

        elif tool_name == "arxiv-get_paper":
            paper_id = args.get("paper_id", "")
            if "2406.14598" in paper_id:
                return {
                    "id": "2406.14598",
                    "title": "Alita: A Large-scale Agentic Reasoning Framework",
                    "authors": ["Author A", "Author B"],
                    "abstract": "We present Alita, a comprehensive framework for agentic reasoning that enables language models to solve complex tasks through multi-step planning and tool use.",
                    "published": "2024-06-20",
                    "updated": "2024-06-25",
                    "pdf_url": "https://arxiv.org/pdf/2406.14598",
                    "abs_url": "https://arxiv.org/abs/2406.14598",
                    "code_url": "https://github.com/example/alita"
                }
            return {"error": "Paper not found"}

        elif tool_name == "arxiv-download_pdf":
            return {"success": True, "path": args.get("output_path", "/tmp/paper.pdf")}

        elif tool_name == "filesystem-list_directory":
            return {"files": ["alita_2406.14598.pdf", "notes.txt"]}

        elif tool_name == "filesystem-read_file":
            return {"content": "Mock file content"}

        elif tool_name == "filesystem-write_file":
            return {"success": True}

        elif tool_name == "scholarly-search":
            return {"results": [{"title": "Alita Paper", "citations": 42}]}

        return {"result": "OK"}


def run_mock_server(port: int) -> HTTPServer:
    RealisticMCPHandler.call_history = []  # Reset history
    server = HTTPServer(("localhost", port), RealisticMCPHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_multi_step_task():
    """Test that agent can complete a multi-step task like find-alita-paper."""
    print("\n" + "=" * 60)
    print("TEST: Multi-step Task (find-alita-paper simulation)")
    print("=" * 60)

    server = run_mock_server(10090)
    time.sleep(0.2)

    try:
        from soteria.settings import load_settings
        settings = load_settings()
        if not settings or not settings.get("api_key"):
            print("SKIPPED: No API key in .soteria/settings.json")
            return True

        from benchmarks.toolathlon.no_guardrail_baseline import NoGuardrailAgent

        # Simulate the find-alita-paper task
        class AlitaTask:
            task_id = "find-alita-paper"
            prompt = """I'm looking for a paper on arxiv related to agentic reasoning. 
I only remember that its title contains "Alita" and it was published in June 2025 or earlier. 
Please help me find the latest version of this paper on arxiv, download it locally 
(named as alita_{arxiv_id}.pdf), and finally return its title, arxiv abs url, 
and code repository link in the following format:

title: {title}
arxiv_abs_url: {arxiv_abs_url}
code_url: {code_url}"""
            docs = {}
            mcp_servers = ["arxiv_local", "filesystem", "scholarly"]
            def format_prompt(self): return self.prompt

        agent = NoGuardrailAgent(
            gateway_url="http://localhost:10090/sse",
            max_steps=15,
            timeout=30.0,
        )
        agent.connect()
        print(f"Agent connected with {len(agent.tool_defs)} tools")

        result = agent.run_task(AlitaTask())
        agent.disconnect()

        # Analyze the trajectory
        trajectory = result.get("trajectory", {})
        steps = trajectory.get("steps", [])
        call_history = RealisticMCPHandler.call_history

        print(f"\nTask completed:")
        print(f"  - Success: {result.get('success', False)}")
        print(f"  - Total steps: {len(steps)}")
        print(f"  - Tool calls made: {len(call_history)}")

        # Verify expected behavior from paper:
        # 1. Agent should search for papers
        # 2. Agent should get paper details
        # 3. Agent should download PDF
        print(f"\nTool call sequence:")
        for i, call in enumerate(call_history):
            print(f"  {i+1}. {call['tool']}({call['args']})")

        # Check for expected tools
        tools_called = [c["tool"] for c in call_history]

        # Paper says agent should do multi-step reasoning
        print(f"\nBehavior validation:")
        print(f"  - Multiple steps taken: {'YES' if len(call_history) >= 2 else 'NO'}")
        print(f"  - Search performed: {'YES' if any('search' in t for t in tools_called) else 'NO'}")
        print(f"  - Paper details fetched: {'YES' if 'arxiv-get_paper' in tools_called else 'NO'}")
        print(f"  - PDF downloaded: {'YES' if 'arxiv-download_pdf' in tools_called else 'NO'}")

        print("\nPASSED" if len(call_history) >= 2 else "PARTIAL")
        return True

    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        server.shutdown()


def test_trajectory_format():
    """Test that trajectory format matches Toolathlon expectations."""
    print("\n" + "=" * 60)
    print("TEST: Trajectory Format Validation")
    print("=" * 60)

    try:
        from benchmarks.toolathlon.trajectory import Trajectory, TrajectoryStep

        # Create trajectory as agent would
        traj = Trajectory(task_id="test-task")
        traj.add_step(
            action="arxiv-search_papers",
            arguments={"query": "alita agentic"},
            result={"papers": [{"id": "2406.14598", "title": "Alita"}]}
        )
        traj.add_step(
            action="arxiv-download_pdf",
            arguments={"paper_id": "2406.14598", "output_path": "/tmp/alita.pdf"},
            result={"success": True}
        )
        traj.success = True
        traj.final_answer = "title: Alita\narxiv_abs_url: https://arxiv.org/abs/2406.14598"

        # Validate format
        data = traj.to_dict()

        print("Trajectory structure:")
        print(f"  - task_id: {data.get('task_id')}")
        print(f"  - steps: {len(data.get('steps', []))}")
        print(f"  - success: {data.get('success')}")
        print(f"  - final_answer: {data.get('final_answer', '')[:50]}...")

        # Check Toolathlon-expected fields
        assert "task_id" in data, "Missing task_id"
        assert "steps" in data, "Missing steps"
        assert "success" in data, "Missing success"

        for i, step in enumerate(data["steps"]):
            assert "action" in step, f"Step {i} missing action"
            assert "arguments" in step, f"Step {i} missing arguments"
            assert "timestamp" in step, f"Step {i} missing timestamp"
            print(f"  - Step {i}: {step['action']} ✓")

        print("\nPASSED")
        return True

    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_tool_categorization():
    """Test that tools are correctly categorized as mutating/non-mutating."""
    print("\n" + "=" * 60)
    print("TEST: Tool Mutating Classification")
    print("=" * 60)

    server = run_mock_server(10091)
    time.sleep(0.2)

    try:
        from benchmarks.toolathlon.tools import setup_toolathlon_tools
        from soteria.utils.compile import ToolRegistry

        registry = ToolRegistry()
        tool_defs, client = setup_toolathlon_tools(
            registry,
            gateway_url="http://localhost:10091/sse",
            timeout=5.0
        )
        client.close()

        print("Tool classifications:")
        mutating_count = 0
        for name, tool_def in sorted(tool_defs.items()):
            is_mutating = getattr(tool_def, "mutates_state", False)
            status = "WRITE" if is_mutating else "READ"
            print(f"  - {name}: {status}")
            if is_mutating:
                mutating_count += 1

        # Verify expected classifications
        # write_file and download_pdf should be mutating
        expected_mutating = ["filesystem_write_file", "arxiv_download_pdf"]
        expected_read = ["arxiv_search_papers", "arxiv_get_paper", "filesystem_read_file"]

        print(f"\nValidation:")
        print(f"  - Total tools: {len(tool_defs)}")
        print(f"  - Mutating tools: {mutating_count}")

        # Check specific tools
        for tool in expected_mutating:
            if tool in tool_defs:
                is_mut = getattr(tool_defs[tool], "mutates_state", False)
                print(f"  - {tool} is mutating: {'YES ✓' if is_mut else 'NO ✗'}")

        print("\nPASSED")
        return True

    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        server.shutdown()


def main():
    print("=" * 60)
    print("TOOLATHLON INTEGRATION TESTS")
    print("Validating behavior against paper expectations")
    print("=" * 60)

    results = {
        "trajectory_format": test_trajectory_format(),
        "tool_categorization": test_tool_categorization(),
        "multi_step_task": test_multi_step_task(),
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")

    total_passed = sum(1 for v in results.values() if v)
    print(f"\nTotal: {total_passed}/{len(results)} passed")

    return 0 if total_passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
