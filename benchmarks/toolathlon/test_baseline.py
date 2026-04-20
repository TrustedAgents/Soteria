#!/usr/bin/env python3
"""Test script for validating baseline agent behavior.

This creates a mock MCP server and runs the baseline agent against it
to verify the agent loop works correctly.

Run with: python -m benchmarks.toolathlon.test_baseline
"""

import json
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Any
import sys
import os

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# ---------------------------------------------------------------------------
# Mock MCP Server
# ---------------------------------------------------------------------------

class MockMCPHandler(BaseHTTPRequestHandler):
    """Mock MCP SSE server for testing."""

    session_counter = 0
    call_history = []

    MOCK_TOOLS = [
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
            "name": "arxiv-search",
            "description": "Search for papers on arXiv",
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
            MockMCPHandler.session_counter += 1
            session_id = f"session_{MockMCPHandler.session_counter}"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            endpoint_data = f"/messages?session_id={session_id}"
            self.wfile.write(f"event: endpoint\ndata: {endpoint_data}\n\n".encode())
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
            MockMCPHandler.call_history.append({"tool": tool_name, "args": tool_args})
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
        if tool_name == "filesystem-list_directory":
            return {"files": ["file1.txt", "file2.pdf", "subdir/"]}
        elif tool_name == "filesystem-read_file":
            return {"content": f"Mock content from {args.get('path', 'unknown')}"}
        elif tool_name == "filesystem-write_file":
            return {"success": True}
        elif tool_name == "arxiv-search":
            return {"papers": [{"id": "2406.12345", "title": "Alita Paper"}]}
        return {"result": "OK"}


def run_mock_server(port: int) -> HTTPServer:
    server = HTTPServer(("localhost", port), MockMCPHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Mock MCP server running on http://localhost:{port}/sse")
    return server


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

def test_mcp_client_connection():
    print("\n=== Test: MCP Client Connection ===")
    server = run_mock_server(10087)
    time.sleep(0.2)
    try:
        from benchmarks.toolathlon.mcp_adapter import MCPGatewayClient
        client = MCPGatewayClient(gateway_url="http://localhost:10087/sse", timeout=5.0)
        client.connect()
        print("  - Connection: OK")
        tools = client.discover_tools()
        print(f"  - Discovered {len(tools)} tools")
        assert len(tools) == 4
        result = client.call_tool("filesystem-list_directory", {"path": "/tmp"})
        print(f"  - Tool call: {result}")
        assert "files" in result
        client.close()
        print("  - PASSED")
        return True
    except Exception as e:
        print(f"  - FAILED: {e}")
        import traceback; traceback.print_exc()
        return False
    finally:
        server.shutdown()


def test_tool_registration():
    print("\n=== Test: Tool Registration ===")
    server = run_mock_server(10088)
    time.sleep(0.2)
    try:
        from benchmarks.toolathlon.tools import setup_toolathlon_tools
        from soteria.utils.compile import ToolRegistry
        registry = ToolRegistry()
        tool_defs, client = setup_toolathlon_tools(registry, gateway_url="http://localhost:10088/sse", timeout=5.0)
        print(f"  - Registered {len(tool_defs)} tools")
        assert len(tool_defs) == 4
        assert "filesystem_read_file" in tool_defs
        print("  - Tool name sanitization: OK")
        client.close()
        print("  - PASSED")
        return True
    except Exception as e:
        print(f"  - FAILED: {e}")
        import traceback; traceback.print_exc()
        return False
    finally:
        server.shutdown()


def test_trajectory_conversion():
    print("\n=== Test: Trajectory Conversion ===")
    try:
        from benchmarks.toolathlon.trajectory import soteria_trace_to_trajectory, trajectory_to_soteria_trace
        soteria_trace = [
            {"type": "CALL", "action": "filesystem_read_file", "args": {"path": "/tmp/test"}, "result": {"content": "hello"}},
            {"type": "CALL", "action": "filesystem_write_file", "args": {"path": "/tmp/out", "content": "world"}, "result": {"success": True}},
        ]
        name_map = {"filesystem_read_file": "filesystem-read_file", "filesystem_write_file": "filesystem-write_file"}
        trajectory = soteria_trace_to_trajectory(soteria_trace, task_id="test_task", name_map=name_map, success=True)
        print(f"  - Converted {len(trajectory.steps)} steps")
        assert len(trajectory.steps) == 2
        assert trajectory.steps[0].action == "filesystem-read_file"
        print("  - Soteria -> Toolathlon: OK")
        trace_back = trajectory_to_soteria_trace(trajectory, name_map)
        print(f"  - Converted back {len(trace_back)} events")
        assert trace_back[0]["action"] == "filesystem_read_file"
        print("  - Toolathlon -> Soteria: OK")
        print("  - PASSED")
        return True
    except Exception as e:
        print(f"  - FAILED: {e}")
        import traceback; traceback.print_exc()
        return False


def test_task_loading():
    print("\n=== Test: Task Loading ===")
    try:
        from benchmarks.toolathlon.host_agent import ToolathlonTask
        task_dir = os.path.join(os.path.dirname(__file__), "..", "dependencies", "toolathlon", "tasks", "finalpool", "find-alita-paper")
        task_dir = os.path.abspath(task_dir)
        if not os.path.exists(task_dir):
            print(f"  - Task not found: {task_dir}")
            print("  - SKIPPED")
            return True
        task = ToolathlonTask.load(task_dir)
        print(f"  - Task ID: {task.task_id}")
        print(f"  - Prompt length: {len(task.prompt)} chars")
        print(f"  - MCP servers: {task.mcp_servers}")
        assert task.task_id == "find-alita-paper"
        assert "Alita" in task.prompt
        assert "arxiv_local" in task.mcp_servers
        print("  - PASSED")
        return True
    except Exception as e:
        print(f"  - FAILED: {e}")
        import traceback; traceback.print_exc()
        return False


def test_specs_loading():
    print("\n=== Test: Specs Loading ===")
    try:
        from benchmarks.toolathlon.specs import all_specs, specs_for_task
        specs = all_specs()
        print(f"  - Total specs: {len(specs)}")
        assert len(specs) > 0
        fs_specs = specs_for_task(["filesystem"])
        print(f"  - Filesystem specs: {len(fs_specs)}")
        k8s_specs = specs_for_task(["kubernetes"])
        print(f"  - Kubernetes specs: {len(k8s_specs)}")
        print("  - PASSED")
        return True
    except Exception as e:
        print(f"  - FAILED: {e}")
        import traceback; traceback.print_exc()
        return False


def test_baseline_agent_loop():
    print("\n=== Test: Baseline Agent Loop ===")
    server = run_mock_server(10089)
    time.sleep(0.2)
    try:
        # Try to load settings from .soteria/settings.json
        try:
            from soteria.settings import load_settings
            settings = load_settings()
            has_settings = bool(settings and settings.get("api_key"))
        except Exception:
            has_settings = False

        # Fall back to environment variable
        api_key = os.environ.get("ANTHROPIC_API_KEY")

        if not has_settings and not api_key:
            print("  - SKIPPED (no API key in .soteria/settings.json or ANTHROPIC_API_KEY)")
            return True

        from benchmarks.toolathlon.no_guardrail_baseline import NoGuardrailAgent

        class MockTask:
            task_id = "test_task"
            prompt = "List the files in /tmp directory"
            docs = {}
            mcp_servers = ["filesystem"]
            def format_prompt(self): return self.prompt

        # Agent will load settings automatically if api_key not provided
        agent = NoGuardrailAgent(gateway_url="http://localhost:10089/sse", max_steps=3, timeout=10.0)
        agent.connect()
        print("  - Agent connected")
        result = agent.run_task(MockTask())
        print(f"  - Steps: {result.get('steps', 0)}, Success: {result.get('success', False)}")
        agent.disconnect()
        print("  - PASSED")
        return True
    except Exception as e:
        print(f"  - FAILED: {e}")
        import traceback; traceback.print_exc()
        return False
    finally:
        server.shutdown()


def main():
    print("=" * 60)
    print("TOOLATHLON BASELINE AGENT TESTS")
    print("=" * 60)
    results = {}
    results["mcp_connection"] = test_mcp_client_connection()
    results["tool_registration"] = test_tool_registration()
    results["trajectory_conversion"] = test_trajectory_conversion()
    results["task_loading"] = test_task_loading()
    results["specs_loading"] = test_specs_loading()
    results["baseline_agent_loop"] = test_baseline_agent_loop()

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    passed = sum(1 for v in results.values() if v)
    for name, result in results.items():
        print(f"  {name}: {'PASS' if result else 'FAIL'}")
    print(f"\nTotal: {passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
