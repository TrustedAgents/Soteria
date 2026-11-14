"""Typed policy views retain attempts even when execution has no successful result."""

from collections.abc import Iterable, Mapping

from soteria.interfaces.tools import ToolDefinition
from soteria.language.types import conforms
from soteria.language.values import FrozenMap, freeze
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus


class TraceError(ValueError):
    pass


class TraceIndex:
    """Validated append-only logs with a noncommitting proposed-call overlay.

    Rows and cached views are immutable. Appending validates only the new event;
    arbitrary external histories still go through ``trace_bindings`` below.
    """

    def __init__(self, tools, task):
        self.tools, self.task = tools, freeze(task)
        self.attempts = {identifier: () for identifier in tools}
        self.results = {identifier: () for identifier in tools}
        self.ids = set()
        self.last_index = 0
        self._view = None

    def append(self, event):
        if event.index != self.last_index + 1 or event.request.id in self.ids:
            raise TraceError("History indices must be contiguous and call IDs unique")
        tool = self.tools.get(event.request.tool)
        if tool is None or not conforms(event.request.arguments, tool.parameters):
            raise TraceError("History contains an unknown tool or invalid arguments")
        if event.outcome.status == OutcomeStatus.INVALID:
            raise TraceError(f"History contains an unrepresentable result: {event.request.id}")
        if event.outcome.status == OutcomeStatus.SUCCESS and not conforms(
            event.outcome.result, tool.result
        ):
            raise TraceError(f"Successful result has an invalid schema: {event.request.id}")
        row = freeze({"args": event.request.arguments, "index": event.index})
        self.attempts[tool.id] += (row,)
        if event.outcome.status == OutcomeStatus.SUCCESS:
            self.results[tool.id] += (freeze({**row, "result": event.outcome.result}),)
        self.last_index = event.index
        self.ids.add(event.request.id)
        self._view = None

    def bindings(self, pending=None):
        if self._view is None:
            self._view = freeze(
                {"attempts": self.attempts, "results": self.results, "task": self.task}
            )
        if pending is None:
            return self._view
        tool = self.tools.get(pending.tool)
        if (
            pending.id in self.ids
            or tool is None
            or not conforms(pending.arguments, tool.parameters)
        ):
            raise TraceError("Invalid pending call")
        attempts = dict(self._view["attempts"])
        attempts[tool.id] += (freeze({"args": pending.arguments, "index": self.last_index + 1}),)
        return freeze({**self._view, "attempts": attempts})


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
