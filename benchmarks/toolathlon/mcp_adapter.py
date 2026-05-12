"""MCP SSE Client and ToolDef Bridge for Toolathlon.

This module provides the bridge between Toolathlon's MCP SSE gateway and
Soteria's tool registry system.

MCP SSE protocol (used by Toolathlon's container_tool_gateway):
  1. Client opens a persistent GET /sse connection.
  2. Server sends `event: endpoint\\ndata: /messages/?session_id=xxx` once.
  3. Client POSTs JSON-RPC requests to the messages URL (fire-and-forget).
  4. Server pushes responses as SSE events on the *persistent* GET connection.

The key mistake to avoid: do NOT try to read the response from the POST body.
Responses only arrive on the long-lived SSE stream.

Key components:
- _AsyncLoopThread: Background event loop for async->sync bridging
- MCPGatewayClient: SSE client for MCP gateway communication
- register_mcp_tools: Dynamic tool registration from MCP discovery
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from loguru import logger

from soteria.utils.compile import ToolRegistry, tool_def_from_callable

from .result_types import TOOL_RESULT_TYPES


# ---------------------------------------------------------------------------
# Async Loop Thread — Background event loop for sync/async bridging
# ---------------------------------------------------------------------------

class _AsyncLoopThread:
    """Persistent asyncio event loop running in a daemon thread."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._started.wait(timeout=5.0)
        if self._loop is None:
            raise RuntimeError("Failed to start async event loop")

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()

    def run_sync(self, coro, timeout: float = 60.0) -> Any:
        if self._loop is None:
            raise RuntimeError("Event loop not started")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def close(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._loop = None


# ---------------------------------------------------------------------------
# SSE Parsing Helpers
# ---------------------------------------------------------------------------

def _parse_sse_event(lines: list[str]) -> tuple[str | None, str | None]:
    """Parse SSE event from accumulated lines.

    Returns:
        (event_type, data) tuple. Both may be None if incomplete.
    """
    event_type = None
    data_lines = []

    for line in lines:
        if line.startswith("event:"):
            event_type = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())

    data = "\n".join(data_lines) if data_lines else None
    return event_type, data


# ---------------------------------------------------------------------------
# MCP Gateway Client
# ---------------------------------------------------------------------------

class MCPGatewayClient:
    """Client for Toolathlon's MCP SSE gateway.

    The MCP SSE protocol keeps the initial GET /sse connection open.  Responses
    to POST requests arrive as SSE events on that persistent stream.  This
    client runs a background reader task so any number of request/response
    pairs can be multiplexed over the single SSE channel.

    Usage:
        with MCPGatewayClient("http://localhost:10086/sse") as client:
            tools = client.discover_tools()
            result = client.call_tool("filesystem-read_file", {"path": "/tmp/test"})
    """

    def __init__(self, gateway_url: str, timeout: float = 30.0) -> None:
        self.gateway_url = gateway_url
        self.timeout = timeout

        self._loop_thread = _AsyncLoopThread()
        self._http_client: httpx.AsyncClient | None = None
        self._messages_url: str | None = None
        self._session_id: str | None = None
        self._request_id: int = 0

        # Maps request_id -> asyncio.Future (resolved when SSE response arrives)
        self._pending: dict[int, asyncio.Future] = {}
        self._sse_task: asyncio.Task | None = None

    async def _connect_async(self) -> None:
        """Establish SSE connection, start background reader, wait for endpoint."""
        # Long timeout for the persistent SSE connection; individual calls use self.timeout
        self._http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=None, write=self.timeout, pool=self.timeout)
        )

        endpoint_ready: asyncio.Event = asyncio.Event()

        async def sse_reader() -> None:
            """Background task: read SSE events and resolve pending futures."""
            try:
                async with self._http_client.stream("GET", self.gateway_url) as response:
                    response.raise_for_status()
                    current_lines: list[str] = []

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()

                        if not line:
                            # Empty line = end of one SSE event block
                            if current_lines:
                                _event_type, data = _parse_sse_event(current_lines)
                                current_lines = []

                                if data:
                                    if not endpoint_ready.is_set():
                                        # First event: endpoint URL
                                        endpoint_path = data.strip()
                                        base = self.gateway_url.rsplit("/", 1)[0]
                                        self._messages_url = f"{base}{endpoint_path}"
                                        if "session_id=" in self._messages_url:
                                            self._session_id = (
                                                self._messages_url
                                                .split("session_id=")[1]
                                                .split("&")[0]
                                            )
                                        logger.info(f"MCP gateway connected: {self._messages_url}")
                                        endpoint_ready.set()
                                    else:
                                        # Subsequent events: JSON-RPC responses
                                        try:
                                            parsed = json.loads(data)
                                        except json.JSONDecodeError:
                                            continue

                                        if isinstance(parsed, dict):
                                            resp_id = parsed.get("id")
                                            fut = self._pending.pop(resp_id, None)
                                            if fut is not None and not fut.done():
                                                fut.set_result(parsed)
                            continue

                        current_lines.append(line)

            except Exception as exc:
                # Wake up anyone still waiting so they get an error
                if not endpoint_ready.is_set():
                    endpoint_ready.set()  # unblock _connect_async
                for fut in self._pending.values():
                    if not fut.done():
                        fut.set_exception(exc)
                self._pending.clear()
                logger.debug(f"SSE reader exited: {exc}")

        self._sse_task = asyncio.ensure_future(sse_reader())

        try:
            await asyncio.wait_for(endpoint_ready.wait(), timeout=self.timeout)
        except asyncio.TimeoutError:
            raise TimeoutError(f"MCP gateway did not send endpoint within {self.timeout}s")

        if self._messages_url is None:
            raise ValueError("Failed to get endpoint from SSE stream")

    def connect(self) -> None:
        """Connect to the MCP gateway (sync wrapper)."""
        self._loop_thread.start()
        self._loop_thread.run_sync(self._connect_async(), timeout=self.timeout + 5.0)

    async def _send_request_async(self, method: str, params: dict | None = None) -> dict:
        """POST a JSON-RPC request; wait for the response via the SSE stream."""
        if self._http_client is None or self._messages_url is None:
            raise RuntimeError("Client not connected")

        self._request_id += 1
        request_id = self._request_id

        loop = asyncio.get_event_loop()
        fut: asyncio.Future = loop.create_future()
        self._pending[request_id] = fut

        payload: dict = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            payload["params"] = params

        logger.debug(f"MCP request: {method} (id={request_id})")

        # POST is fire-and-forget; the actual response comes via the SSE stream.
        post_response = await self._http_client.post(
            self._messages_url,
            json=payload,
            headers={"Content-Type": "application/json"},
        )
        post_response.raise_for_status()

        # Wait for the SSE reader to resolve our future.
        try:
            return await asyncio.wait_for(fut, timeout=self.timeout)
        except asyncio.TimeoutError:
            self._pending.pop(request_id, None)
            raise TimeoutError(f"No SSE response for request {request_id} within {self.timeout}s")

    def discover_tools(self) -> list[dict]:
        """Discover available tools from the MCP gateway."""
        response = self._loop_thread.run_sync(
            self._send_request_async("tools/list"),
            timeout=self.timeout + 5.0,
        )

        if "error" in response:
            raise RuntimeError(f"tools/list failed: {response['error']}")

        tools = response.get("result", {}).get("tools", [])
        logger.info(f"Discovered {len(tools)} MCP tools")
        return tools

    def call_tool(self, name: str, arguments: dict) -> Any:
        """Call a tool via the MCP gateway."""
        response = self._loop_thread.run_sync(
            self._send_request_async("tools/call", {"name": name, "arguments": arguments}),
            timeout=self.timeout + 5.0,
        )

        if "error" in response:
            raise RuntimeError(f"Tool {name} failed: {response['error']}")

        result = response.get("result", {})

        if "content" in result:
            content = result["content"]
            if isinstance(content, list) and len(content) > 0:
                first = content[0]
                if isinstance(first, dict) and first.get("type") == "text":
                    text = first.get("text", "")
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        return text
            return content

        if result.get("isError"):
            raise RuntimeError(f"Tool {name} returned error: {result}")

        return result

    async def _close_async(self) -> None:
        if self._sse_task is not None:
            self._sse_task.cancel()
            try:
                await self._sse_task
            except (asyncio.CancelledError, Exception):
                pass
            self._sse_task = None
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def close(self) -> None:
        try:
            self._loop_thread.run_sync(self._close_async(), timeout=10.0)
        except Exception:
            pass
        self._loop_thread.close()

    def __enter__(self) -> "MCPGatewayClient":
        self.connect()
        return self

    def __exit__(self, *args) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Type Mapping
# ---------------------------------------------------------------------------

def _json_schema_to_python_type(schema: dict) -> type:
    json_type = schema.get("type", "string")
    if json_type == "string":
        return str
    elif json_type == "integer":
        return int
    elif json_type == "number":
        return float
    elif json_type == "boolean":
        return bool
    elif json_type == "array":
        items_type = schema.get("items", {}).get("type", "string")
        inner = {"string": str, "integer": int, "number": float, "boolean": bool}.get(items_type, str)
        return list[inner]
    elif json_type == "object":
        return dict
    elif json_type == "null":
        return type(None)
    else:
        return str


def _sanitize_tool_name(name: str) -> str:
    """Convert MCP tool name to valid Python identifier (hyphens → underscores)."""
    return name.replace("-", "_")


# ---------------------------------------------------------------------------
# Tool Registration
# ---------------------------------------------------------------------------

_MUTATING_PREFIXES = (
    "create_", "update_", "delete_", "send_", "cancel_",
    "post_", "put_", "patch_", "insert_", "remove_",
    "archive_", "publish_", "complete_", "write_", "set_",
    "add_", "modify_", "drop_", "truncate_",
)


def _make_mcp_wrapper(
    client: MCPGatewayClient,
    tool_name: str,
    param_names: list[str],
    description: str,
) -> Callable:
    def wrapper(*args, **kwargs) -> Any:
        arguments: dict = {}
        for i, arg in enumerate(args):
            if i < len(param_names):
                arguments[param_names[i]] = arg
        arguments.update(kwargs)
        return client.call_tool(tool_name, arguments)

    sanitized = _sanitize_tool_name(tool_name)
    wrapper.__name__ = sanitized
    wrapper.__qualname__ = sanitized
    wrapper.__doc__ = description
    return wrapper


def register_mcp_tools(
    client: MCPGatewayClient,
    tool_registry: ToolRegistry,
    mutating_tool_names: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Register MCP tools with Soteria's tool registry.

    Returns:
        (tool_defs dict, name_map dict) where name_map maps sanitized → original MCP name.
    """
    tools = client.discover_tools()

    tool_defs: dict = {}
    name_map: dict = {}

    for tool in tools:
        mcp_name = tool.get("name", "")
        description = tool.get("description", "")
        input_schema = tool.get("inputSchema", {})

        properties = input_schema.get("properties", {})
        param_names = list(properties.keys())
        param_types = {pname: _json_schema_to_python_type(pschema)
                       for pname, pschema in properties.items()}

        wrapper = _make_mcp_wrapper(client, mcp_name, param_names, description)
        sanitized_name = _sanitize_tool_name(mcp_name)

        if mutating_tool_names is not None:
            mutates = mcp_name in mutating_tool_names or sanitized_name in mutating_tool_names
        else:
            name_parts = mcp_name.replace("-", "_").lower().split("_")
            tool_action = "_".join(name_parts[1:]) if len(name_parts) > 1 else name_parts[0]
            mutates = any(tool_action.startswith(p.rstrip("_")) for p in _MUTATING_PREFIXES)

        try:
            rtype = TOOL_RESULT_TYPES.get(sanitized_name, str)
            tool_def = tool_def_from_callable(
                wrapper,
                tool_registry,
                name=sanitized_name,
                param_types=param_types,
                result_type=rtype,
                mutates_state=mutates,
            )
            tool_defs[sanitized_name] = tool_def
            name_map[sanitized_name] = mcp_name
            logger.debug(f"Registered MCP tool: {mcp_name} -> {sanitized_name} (mutates={mutates})")
        except Exception as e:
            logger.warning(f"Failed to register tool {mcp_name}: {e}")

    logger.info(f"Registered {len(tool_defs)} MCP tools with Soteria")
    return tool_defs, name_map
