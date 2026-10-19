"""Local dispatch uses exactly the same authorization and callback path as a host."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from soteria.interfaces.configuration import ConfigurationError, ConfigurationSnapshot
from soteria.interfaces.tools import ToolBinding, ToolDefinition, ToolExecutor
from soteria.language.values import thaw
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Authorization, CallFeedback, Session


class ToolFailed(Exception):
    """An adapter reports a definite failed outcome, without a successful result.

    Use only when the adapter knows the outcome. An ordinary exception, timeout,
    or cancellation is treated as uncertain because external effects may exist.
    """


class CallableExecutor:
    def __init__(
        self,
        tools: Iterable[ToolDefinition],
        handlers: Mapping[str, Callable[..., object]],
    ):
        tools = tuple(tools)
        if len({tool.id for tool in tools}) != len(tools):
            raise ConfigurationError("Duplicate executor tool ID")
        if set(handlers) != {tool.id for tool in tools} or not all(
            callable(fn) for fn in handlers.values()
        ):
            raise ConfigurationError("Every declared tool requires exactly one callable handler")
        self.bindings = tuple(ToolBinding(tool.id, tool.parameters, tool.result) for tool in tools)
        self._handlers = MappingProxyType(dict(handlers))

    def execute(self, tool_id: str, arguments: dict[str, object]) -> object:
        return self._handlers[tool_id](**arguments)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    authorization: Authorization
    feedback: CallFeedback | None

    @property
    def dispatched(self) -> bool:
        return self.feedback is not None


class MediatedExecutor:
    def __init__(self, snapshot: ConfigurationSnapshot, executor: ToolExecutor):
        self._snapshot = snapshot
        self._executor = executor
        if not callable(getattr(executor, "execute", None)):
            raise ConfigurationError("Executor must supply an execute method and tool bindings")
        try:
            bindings = tuple(executor.bindings)
        except (AttributeError, TypeError) as exc:
            raise ConfigurationError("Executor must declare its tool bindings") from exc
        if any(not isinstance(binding, ToolBinding) for binding in bindings):
            raise ConfigurationError("Executor bindings must use ToolBinding")
        expected = {
            tool.id: ToolBinding(tool.id, tool.parameters, tool.result) for tool in snapshot.tools
        }
        actual = {binding.tool_id: binding for binding in bindings}
        if len(actual) != len(bindings) or actual != expected:
            raise ConfigurationError(
                "Executor bindings do not match the configured tool IDs and schemas"
            )

    def execute(self, session: Session, request: CallRequest) -> ExecutionResult:
        if session.snapshot.fingerprint != self._snapshot.fingerprint:
            raise ConfigurationError("Session and executor have different configurations")
        authorization = session.before_call(request)
        if not authorization.allowed:
            return ExecutionResult(authorization, None)
        request = authorization.ticket.request
        try:
            returned = self._executor.execute(request.tool, thaw(request.arguments))
            outcome = (
                returned
                if isinstance(returned, ToolOutcome)
                else ToolOutcome(OutcomeStatus.SUCCESS, returned)
            )
        except ToolFailed as exc:
            outcome = ToolOutcome(OutcomeStatus.FAILED, message=str(exc))
        except BaseException as exc:
            outcome = ToolOutcome(OutcomeStatus.UNCERTAIN, message=f"{type(exc).__name__}: {exc}")
            feedback = session.after_call(authorization.ticket, outcome)
            if not isinstance(exc, Exception):
                raise  # Preserve cancellation after recording the uncertain execution.
            return ExecutionResult(authorization, feedback)
        return ExecutionResult(authorization, session.after_call(authorization.ticket, outcome))
