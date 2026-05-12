"""Lightweight message data model for Soteria agents.

Defines Soteria-native message types compatible with LiteLLM's
expected dict format.  Provides conversion functions to/from LiteLLM
and a ``MessageAdapter`` protocol for pluggable external-format
conversion (tau2-bench, LangChain, custom UIs, etc.).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Message types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SystemMessage:
    content: str
    role: str = "system"


@dataclass(frozen=True)
class UserMessage:
    content: str
    role: str = "user"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AssistantMessage:
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    role: str = "assistant"
    usage: dict[str, int] | None = None
    cost: float | None = None

    def is_tool_call(self) -> bool:
        return self.tool_calls is not None and len(self.tool_calls) > 0


@dataclass(frozen=True)
class ToolMessage:
    tool_call_id: str
    content: str
    role: str = "tool"
    error: bool = False


Message = SystemMessage | UserMessage | AssistantMessage | ToolMessage


# ---------------------------------------------------------------------------
# LiteLLM conversion
# ---------------------------------------------------------------------------

def to_litellm_dicts(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert Soteria messages to LiteLLM-compatible dicts."""
    result: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            result.append({"role": "system", "content": msg.content})

        elif isinstance(msg, UserMessage):
            result.append({"role": "user", "content": msg.content})

        elif isinstance(msg, AssistantMessage):
            d: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if msg.is_tool_call():
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "name": tc.name,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls  # type: ignore[union-attr]
                ]
            result.append(d)

        elif isinstance(msg, ToolMessage):
            result.append({
                "role": "tool",
                "content": msg.content,
                "tool_call_id": msg.tool_call_id,
            })

        else:
            raise TypeError(f"Unknown message type: {type(msg)}")

    return result


def from_litellm_response(response: Any) -> AssistantMessage:
    """Parse a ``litellm.ModelResponse`` into an :class:`AssistantMessage`."""
    choice = response.choices[0]
    message = choice.message

    tool_calls: list[ToolCall] | None = None
    if getattr(message, "tool_calls", None):
        tool_calls = []
        for tc in message.tool_calls:
            args_raw = tc.function.arguments
            try:
                arguments = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                arguments = {"_raw": args_raw}
            tool_calls.append(ToolCall(
                id=tc.id or str(uuid.uuid4()),
                name=tc.function.name,
                arguments=arguments,
            ))

    usage_dict: dict[str, int] | None = None
    if getattr(response, "usage", None):
        usage_dict = {
            "prompt_tokens": response.usage.prompt_tokens or 0,
            "completion_tokens": response.usage.completion_tokens or 0,
        }

    cost: float | None = None
    try:
        from litellm import completion_cost
        cost = completion_cost(completion_response=response)
    except Exception:
        pass

    return AssistantMessage(
        content=message.content,
        tool_calls=tool_calls if tool_calls else None,
        usage=usage_dict,
        cost=cost,
    )


# ---------------------------------------------------------------------------
# MessageAdapter protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class MessageAdapter(Protocol):
    """Protocol for converting between Soteria messages and external formats.

    Implementors provide conversion to/from their framework's message types
    (tau2-bench, LangChain, custom chat UI, etc.).  The Orchestrator uses
    this to remain framework-agnostic.
    """

    def to_external(self, msg: Message) -> Any:
        """Convert a Soteria message to the external format."""
        ...

    def from_external(self, msg: Any) -> Message:
        """Convert an external message to a Soteria message."""
        ...

    def extract_text(self, msg: Any) -> str:
        """Extract plain text content from an external message."""
        ...

    def extract_tool_result(self, msg: Any) -> tuple[str, str, bool]:
        """Extract ``(tool_call_id, content, is_error)`` from an external tool result."""
        ...
