#!/usr/bin/env python3
"""Run Toolathlon tasks with mock MCP servers (no Docker required).

This validates agent behavior against real task prompts using simulated tools.
"""

import json
import threading
import time
import sys
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from benchmarks.toolathlon.host_agent import ToolathlonTask
from benchmarks.toolathlon.no_guardrail_baseline import NoGuardrailAgent
from loguru import logger


class MockMCPHandler(BaseHTTPRequestHandler):
    """Mock MCP server with realistic tool responses."""
    
    session_counter = 0
    call_history = []
    
    # Tools available for different MCP servers
    TOOLS_BY_SERVER = {
        "arxiv_local": [
            {"name": "arxiv-search_papers", "description": "Search arXiv for papers", 
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}},
            {"name": "arxiv-get_paper", "description": "Get paper details by ID",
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
        ],
        "scholarly": [
            {"name": "scholarly-search", "description": "Search Google Scholar",
             "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
        ],
    }
    
    # Configure which servers to enable
    enabled_servers = ["arxiv_local", "filesystem", "scholarly"]
    
    def log_message(self, format, *args):
        pass  # Suppress HTTP logs
    
    def do_GET(self):
        if "/sse" in self.path:
            MockMCPHandler.session_counter += 1
            session_id = f"session_{MockMCPHandler.session_counter}"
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
            # Return tools for all enabled servers
            tools = []
            for server in self.enabled_servers:
                tools.extend(self.TOOLS_BY_SERVER.get(server, []))
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments", {})
            MockMCPHandler.call_history.append({"tool": tool_name, "args": tool_args})
            result = self._mock_response(tool_name, tool_args)
            response = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
        else:
            response = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
        
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(f"event: message\ndata: {json.dumps(response)}\n\n".encode())
        self.wfile.flush()
    
    def _mock_response(self, tool_name: str, args: dict):
        """Generate realistic mock responses with clear guidance."""
        if tool_name == "arxiv-search_papers":
            query = args.get("query", "").lower()
            if "alita" in query:
                return {
                    "total_results": 1,
                    "papers": [{
                        "paper_id": "2406.14598",
                        "title": "Alita: A Large-Scale Agentic Reasoning Dataset",
                        "authors": ["Wang, Chen", "Liu, Yang", "Zhang, Wei"],
                        "abstract": "We present Alita, a large-scale dataset for training agentic reasoning in large language models. The dataset contains over 100K examples covering multi-step reasoning tasks.",
                        "published_date": "2025-06-15",
                        "arxiv_url": "https://arxiv.org/abs/2406.14598",
                        "code_url": "https://github.com/GAIR-NLP/Alita",
                        "categories": ["cs.AI", "cs.CL"]
                    }],
                    "note": "Found the Alita paper (2406.14598). Code available at https://github.com/GAIR-NLP/Alita"
                }
            return {"total_results": 0, "papers": [], "note": f"No papers found for '{query}'"}

        elif tool_name == "arxiv-get_paper":
            paper_id = args.get("paper_id", "")
            return {
                "paper_id": paper_id,
                "title": "Alita: A Large-Scale Agentic Reasoning Dataset",
                "authors": ["Wang, Chen", "Liu, Yang", "Zhang, Wei"],
                "abstract": "We present Alita, a large-scale dataset for training agentic reasoning...",
                "arxiv_url": f"https://arxiv.org/abs/{paper_id}",
                "pdf_url": f"https://arxiv.org/pdf/{paper_id}.pdf",
                "code_url": "https://github.com/GAIR-NLP/Alita",
                "published_date": "2025-06-15"
            }

        elif tool_name == "arxiv-download_pdf":
            paper_id = args.get("paper_id", "2406.14598")
            filename = args.get("filename", f"alita_{paper_id}.pdf")
            return {
                "success": True,
                "downloaded_file": filename,
                "paper_id": paper_id,
                "file_size_bytes": 1548000,
                "note": f"Successfully downloaded PDF to {filename}. Task complete!"
            }

        elif tool_name == "filesystem-list_directory":
            return {"files": ["file1.txt", "file2.pdf", "data/"], "path": args.get("path", "/")}

        elif tool_name == "filesystem-read_file":
            return {"content": f"Contents of {args.get('path', 'file')}", "size": 100}

        elif tool_name == "filesystem-write_file":
            return {"success": True, "bytes_written": len(args.get("content", ""))}

        elif tool_name == "scholarly-search":
            query = args.get("query", "").lower()
            if "alita" in query:
                return {
                    "results": [{
                        "title": "Alita: A Large-Scale Agentic Reasoning Dataset",
                        "authors": "Wang, Chen et al.",
                        "year": 2025,
                        "citations": 42,
                        "arxiv_url": "https://arxiv.org/abs/2406.14598",
                        "code_url": "https://github.com/GAIR-NLP/Alita",
                        "source": "arXiv"
                    }],
                    "note": "Found Alita paper. Code repository: https://github.com/GAIR-NLP/Alita"
                }
            return {"results": [], "note": f"No results for '{query}'"}

        return {"result": "OK"}


def run_mock_server(port: int, servers: list[str]) -> HTTPServer:
    """Start mock MCP server."""
    MockMCPHandler.enabled_servers = servers
    MockMCPHandler.call_history = []
    server = HTTPServer(("localhost", port), MockMCPHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def run_task(task_dir: Path, port: int = 10095) -> dict:
    """Run a single task with mock MCP."""
    task = ToolathlonTask.load(task_dir)
    logger.info(f"Running task: {task.task_id}")
    logger.info(f"  MCP servers: {task.mcp_servers}")
    logger.info(f"  Prompt preview: {task.prompt[:200]}...")
    
    # Start mock server with task's required MCP servers
    server = run_mock_server(port, task.mcp_servers)
    time.sleep(0.3)
    
    try:
        agent = NoGuardrailAgent(
            gateway_url=f"http://localhost:{port}/sse",
            max_steps=30,
            timeout=10.0,
        )
        agent.connect()
        result = agent.run_task(task)
        agent.disconnect()
        
        return {
            "task_id": task.task_id,
            "success": result["success"],
            "steps": result["steps"],
            "tool_calls": MockMCPHandler.call_history.copy(),
            "trajectory": result["trajectory"],
        }
    finally:
        server.shutdown()


def main():
    tasks_dir = Path(__file__).parent.parent / "dependencies" / "toolathlon" / "tasks" / "finalpool"
    
    # Run a few representative tasks
    test_tasks = [
        "find-alita-paper",  # arxiv search task
    ]
    
    print("=" * 60)
    print("TOOLATHLON MOCK BENCHMARK")
    print("Running real tasks with mock MCP servers")
    print("=" * 60)
    
    results = []
    for task_name in test_tasks:
        task_path = tasks_dir / task_name
        if not task_path.exists():
            print(f"\nTask not found: {task_name}")
            continue
        
        print(f"\n{'='*60}")
        print(f"TASK: {task_name}")
        print("=" * 60)
        
        try:
            result = run_task(task_path, port=10095 + len(results))
            results.append(result)
            
            print(f"\nResult:")
            print(f"  Success: {result['success']}")
            print(f"  Steps: {result['steps']}")
            print(f"  Tool calls:")
            for i, call in enumerate(result['tool_calls'], 1):
                print(f"    {i}. {call['tool']}({call['args']})")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results.append({"task_id": task_name, "success": False, "error": str(e)})
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print("=" * 60)
    successful = sum(1 for r in results if r.get("success"))
    print(f"Tasks completed: {successful}/{len(results)}")
    
    return 0 if successful == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
