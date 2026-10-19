"""Typed policy views retain attempts even when execution has no successful result."""

from collections.abc import Iterable, Mapping

from soteria.interfaces.tools import ToolDefinition
from soteria.language.types import conforms
from soteria.language.values import FrozenMap, freeze
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus


class TraceError(ValueError):
    pass


def trace_bindings(
    tools: Mapping[str, ToolDefinition],
    task: FrozenMap,
    events: Iterable[CallEvent],
    pending: CallRequest | None = None,
) -> FrozenMap:
    """Build a complete finite view; pending is a proposed attempt, not a recorded event.

    Invalid successful results raise an explicit error. They cannot silently
    disappear from a policy view and turn a violated rule into a vacuous success.
    """
    attempts = {identifier: [] for identifier in tools}
    results = {identifier: [] for identifier in tools}
    ids: set[str] = set()
    last_index = 0
    for event in events:
        if event.index != last_index + 1 or event.request.id in ids:
            raise TraceError("History indices must be contiguous and call IDs unique")
        last_index = event.index
        ids.add(event.request.id)
        tool = tools.get(event.request.tool)
        if tool is None or not conforms(event.request.arguments, tool.parameters):
            raise TraceError("History contains an unknown tool or invalid arguments")
        row = {"args": event.request.arguments, "index": event.index}
        attempts[tool.id].append(row)
        if event.outcome.status == OutcomeStatus.SUCCESS:
            if not conforms(event.outcome.result, tool.result):
                raise TraceError(f"Successful result has an invalid schema: {event.request.id}")
            results[tool.id].append({**row, "result": event.outcome.result})
        elif event.outcome.status == OutcomeStatus.INVALID:
            raise TraceError(f"History contains an unrepresentable result: {event.request.id}")
    if pending is not None:
        tool = tools.get(pending.tool)
        if pending.id in ids or tool is None or not conforms(pending.arguments, tool.parameters):
            raise TraceError("Invalid pending call")
        attempts[tool.id].append({"args": pending.arguments, "index": last_index + 1})
    return freeze({"attempts": attempts, "results": results, "task": task})
