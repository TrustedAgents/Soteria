"""MCP SSE Client and ToolDef Bridge for Toolathlon.

This module provides the bridge between Toolathlon's MCP SSE gateway and
Soteria's tool registry system.

Key components:
- _AsyncLoopThread: Background event loop for async->sync bridging
- MCPGatewayClient: SSE client for MCP gateway communication
- register_mcp_tools: Dynamic tool registration from MCP discovery
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from loguru import logger

from soteria.utils.compile import ToolRegistry, tool_def_from_callable


# ---------------------------------------------------------------------------
# Async Loop Thread — Background event loop for sync/async bridging
# ---------------------------------------------------------------------------

class _AsyncLoopThread:
    """Persistent asyncio event loop running in a daemon thread.

    This allows sync code (like Soteria's eval_action) to call async MCP
    operations without the overhead of asyncio.run() per call or conflicts
    with DSPy's async internals.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()

    def start(self) -> None:
        """Start the background event loop thread."""
        if self._thread is not None:
            return

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._started.wait(timeout=5.0)
        if self._loop is None:
            raise RuntimeError("Failed to start async event loop")

    def _run_loop(self) -> None:
        """Thread target: create and run the event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()

    def run_sync(self, coro, timeout: float = 60.0) -> Any:
        """Submit a coroutine and block until it completes.

        Args:
            coro: The coroutine to run
            timeout: Maximum wait time in seconds

        Returns:
            The coroutine's result

        Raises:
            TimeoutError: If the coroutine doesn't complete in time
            RuntimeError: If the event loop isn't running
        """
        if self._loop is None:
            raise RuntimeError("Event loop not started")

        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def close(self) -> None:
        """Stop the event loop and join the thread."""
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


async def _read_sse_response(
    response: httpx.Response,
    expected_id: str | int,
    timeout: float = 30.0,
) -> dict:
    """Read SSE stream until we get a JSON-RPC response matching expected_id.

    Args:
        response: The httpx streaming response
        expected_id: The JSON-RPC request ID to match
        timeout: Maximum time to wait for response

    Returns:
        The parsed JSON-RPC response dict

    Raises:
        TimeoutError: If no matching response within timeout
        ValueError: If response is malformed
    """
    import time
    start = time.time()
    current_event_lines: list[str] = []

    async for line in response.aiter_lines():
        if time.time() - start > timeout:
            raise TimeoutError(f"No response for request {expected_id} within {timeout}s")

        line = line.strip()

        if not line:
            # Empty line signals end of SSE event
            if current_event_lines:
                event_type, data = _parse_sse_event(current_event_lines)
                current_event_lines = []

                if data:
                    try:
                        parsed = json.loads(data)
                        # Check if this is our response
                        if isinstance(parsed, dict):
                            resp_id = parsed.get("id")
                            if resp_id == expected_id or str(resp_id) == str(expected_id):
                                return parsed
                    except json.JSONDecodeError:
                        pass  # Not JSON, skip
            continue

        current_event_lines.append(line)

    raise ValueError(f"SSE stream ended without response for {expected_id}")


# ---------------------------------------------------------------------------
# MCP Gateway Client
# ---------------------------------------------------------------------------

@dataclass
class MCPGatewayClient:
    """Client for Toolathlon's MCP SSE gateway.

    Handles the SSE protocol for tool discovery and invocation.

    Usage:
        async with MCPGatewayClient("http://localhost:10086/sse") as client:
            tools = client.discover_tools()
            result = client.call_tool("filesystem-read_file", {"path": "/tmp/test"})
    """

    gateway_url: str
    timeout: float = 30.0

    _loop_thread: _AsyncLoopThread = field(default_factory=_AsyncLoopThread, repr=False)
    _http_client: httpx.AsyncClient | None = field(default=None, repr=False)
    _messages_url: str | None = field(default=None, repr=False)
    _session_id: str | None = field(default=None, repr=False)
    _request_id: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        self._loop_thread.start()

    async def _connect_async(self) -> None:
        """Establish SSE connection and get session endpoint."""
        self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(self.timeout))

        # Connect to SSE endpoint and read the first event (endpoint info)
        async with self._http_client.stream("GET", self.gateway_url) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                line = line.strip()
                if line.startswith("event:") and "endpoint" in line:
                    continue
                if line.startswith("data:"):
                    # Extract the messages URL
                    endpoint_path = line[5:].strip()
                    # Build full URL
                    base = self.gateway_url.rsplit("/", 1)[0]
                    self._messages_url = f"{base}{endpoint_path}"
                    # Extract session ID
                    if "session_id=" in self._messages_url:
                        self._session_id = self._messages_url.split("session_id=")[1].split("&")[0]
                    logger.info(f"MCP gateway connected: {self._messages_url}")
                    return

        raise ValueError("Failed to get endpoint from SSE stream")

    def connect(self) -> None:
        """Connect to the MCP gateway (sync wrapper)."""
        self._loop_thread.run_sync(self._connect_async(), timeout=self.timeout)

    async def _send_request_async(self, method: str, params: dict | None = None) -> dict:
        """Send a JSON-RPC request and wait for response."""
        if self._http_client is None or self._messages_url is None:
            raise RuntimeError("Client not connected")

        self._request_id += 1
        request_id = self._request_id

        payload = {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        logger.debug(f"MCP request: {method} (id={request_id})")

        # Send request and read SSE response
        async with self._http_client.stream(
            "POST",
            self._messages_url,
            json=payload,
            headers={"Content-Type": "application/json"},
        ) as response:
            response.raise_for_status()
            return await _read_sse_response(response, request_id, self.timeout)

    def discover_tools(self) -> list[dict]:
        """Discover available tools from the MCP gateway.

        Returns:
            List of tool definitions with name, description, inputSchema
        """
        response = self._loop_thread.run_sync(
            self._send_request_async("tools/list"),
            timeout=self.timeout,
        )

        if "error" in response:
            raise RuntimeError(f"tools/list failed: {response['error']}")

        tools = response.get("result", {}).get("tools", [])
        logger.info(f"Discovered {len(tools)} MCP tools")
        return tools

    def call_tool(self, name: str, arguments: dict) -> Any:
        """Call a tool via the MCP gateway.

        Args:
            name: The MCP tool name (e.g., "filesystem-read_file")
            arguments: Tool arguments dict

        Returns:
            Tool result (parsed JSON if possible, else raw string)
        """
        response = self._loop_thread.run_sync(
            self._send_request_async("tools/call", {"name": name, "arguments": arguments}),
            timeout=self.timeout,
        )

        if "error" in response:
            error = response["error"]
            raise RuntimeError(f"Tool {name} failed: {error}")

        result = response.get("result", {})

        # Handle MCP tool result format
        if "content" in result:
            content = result["content"]
            if isinstance(content, list) and len(content) > 0:
                first = content[0]
                if isinstance(first, dict) and first.get("type") == "text":
                    text = first.get("text", "")
                    # Try to parse as JSON
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        return text
            return content

        # Check for isError flag
        if result.get("isError"):
            raise RuntimeError(f"Tool {name} returned error: {result}")

        return result

    async def _close_async(self) -> None:
        """Close the HTTP client."""
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    def close(self) -> None:
        """Close the client and release resources."""
        try:
            self._loop_thread.run_sync(self._close_async(), timeout=5.0)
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
    """Convert JSON Schema type to Python type.

    Args:
        schema: JSON Schema dict with "type" field

    Returns:
        Corresponding Python type
    """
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
        # Try to get element type
        items = schema.get("items", {})
        elem_type = _json_schema_to_python_type(items)
        # Return list (we can't parameterize at runtime without typing)
        return list
    elif json_type == "object":
        return dict
    elif json_type == "null":
        return type(None)
    else:
        # Default to str for unknown types
        return str


def _sanitize_tool_name(name: str) -> str:
    """Convert MCP tool name to valid Python identifier.

    Replaces hyphens with underscores since Python identifiers can't have hyphens.

    Args:
        name: MCP tool name (e.g., "filesystem-read_file")

    Returns:
        Sanitized name (e.g., "filesystem_read_file")
    """
    return name.replace("-", "_")


# ---------------------------------------------------------------------------
# Tool Registration
# ---------------------------------------------------------------------------

# Prefixes that indicate a tool mutates state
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
    """Create a sync Python function that wraps an MCP tool call.

    Args:
        client: The MCP gateway client
        tool_name: Original MCP tool name
        param_names: Ordered list of parameter names
        description: Tool description for docstring

    Returns:
        A callable that invokes the MCP tool
    """
    def wrapper(*args, **kwargs) -> Any:
        # Build arguments dict
        arguments = {}

        # Handle positional args
        for i, arg in enumerate(args):
            if i < len(param_names):
                arguments[param_names[i]] = arg

        # Handle keyword args
        arguments.update(kwargs)

        return client.call_tool(tool_name, arguments)

    # Set function metadata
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

    Args:
        client: Connected MCP gateway client
        tool_registry: Soteria tool registry to populate
        mutating_tool_names: Explicit set of tool names that mutate state.
            If None, uses heuristic based on name prefixes.

    Returns:
        Tuple of:
        - dict mapping sanitized name -> ToolDef
        - dict mapping sanitized name -> original MCP name (for trajectory output)
    """
    tools = client.discover_tools()

    tool_defs = {}
    name_map = {}  # sanitized -> original

    for tool in tools:
        mcp_name = tool.get("name", "")
        description = tool.get("description", "")
        input_schema = tool.get("inputSchema", {})

        # Extract parameters
        properties = input_schema.get("properties", {})
        required = set(input_schema.get("required", []))

        param_names = list(properties.keys())
        param_types = {}

        for pname, pschema in properties.items():
            ptype = _json_schema_to_python_type(pschema)
            param_types[pname] = ptype

        # Create wrapper function
        wrapper = _make_mcp_wrapper(client, mcp_name, param_names, description)
        sanitized_name = _sanitize_tool_name(mcp_name)

        # Determine if tool mutates state
        if mutating_tool_names is not None:
            mutates = mcp_name in mutating_tool_names or sanitized_name in mutating_tool_names
        else:
            # Heuristic: check if any part of the name starts with mutating prefix
            name_parts = mcp_name.replace("-", "_").lower().split("_")
            tool_action = "_".join(name_parts[1:]) if len(name_parts) > 1 else name_parts[0]
            mutates = any(tool_action.startswith(p.rstrip("_")) for p in _MUTATING_PREFIXES)

        # Register with Soteria
        try:
            tool_def = tool_def_from_callable(
                wrapper,
                tool_registry,
                name=sanitized_name,
                param_types=param_types,
                result_type=str,  # MCP returns unstructured JSON as string
                mutates_state=mutates,
            )
            tool_defs[sanitized_name] = tool_def
            name_map[sanitized_name] = mcp_name

            logger.debug(f"Registered MCP tool: {mcp_name} -> {sanitized_name} (mutates={mutates})")
        except Exception as e:
            logger.warning(f"Failed to register tool {mcp_name}: {e}")

    logger.info(f"Registered {len(tool_defs)} MCP tools with Soteria")
    return tool_defs, name_map
