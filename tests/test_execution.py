from dataclasses import replace
from types import SimpleNamespace

import pytest

from soteria import (
    ConfigurationError,
    Effects,
    TaskType,
    ToolContract,
    ToolDefinition,
    load_configuration,
)
from soteria.adapters.execution import CallableExecutor, MediatedExecutor, ToolFailed
from soteria.interfaces.tools import ToolBinding
from soteria.language.expressions import literal
from soteria.language.plans import Call, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome, event_data
from soteria.runtime.session import Session

TOOL = ToolDefinition("app.write", RecordType(), Primitive.INT, effects=Effects((), ("data",)))
TASK = TaskType("app.task")
PLAN = PlanDefinition(
    "app.plan",
    "start",
    (
        State("start", (Transition("write", "done", action=Call(TOOL.id)),)),
        State("done", terminal=Terminal.ACCEPT),
    ),
)


def configuration(tool=TOOL):
    return load_configuration(
        tools=[SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(tool,))],
        task_types=(TASK,),
    )


def session(snapshot):
    run = Session(snapshot, TASK.id)
    run.install_unverified_plan(PLAN, {})
    return run


def test_local_and_external_paths_have_identical_history_frontier_and_completion():
    snapshot = configuration()
    local, external = session(snapshot), session(snapshot)
    executor = MediatedExecutor(snapshot, CallableExecutor((TOOL,), {TOOL.id: lambda: 7}))
    request = CallRequest("a", TOOL.id, {})
    result = executor.execute(local, request)
    ticket = external.before_call(request).ticket
    external.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 7))
    assert result.dispatched
    assert tuple(map(event_data, local.history)) == tuple(map(event_data, external.history))
    assert local.frontier == external.frontier
    assert local.before_finish() == external.before_finish()
    assert local.before_finish().allowed


def test_rejected_calls_never_dispatch():
    tool = replace(TOOL, contract=ToolContract(requires=literal(False)))
    snapshot = configuration(tool)
    called = []
    executor = MediatedExecutor(
        snapshot, CallableExecutor((tool,), {tool.id: lambda: called.append(1)})
    )
    run = session(snapshot)
    assert not executor.execute(run, CallRequest("a", tool.id, {})).dispatched
    assert called == [] and run.history == ()


def test_exception_after_side_effect_records_uncertainty_and_prevents_blind_retry():
    snapshot = configuration()
    called = []

    def write():
        called.append(1)
        raise TimeoutError("Reply lost")

    executor = MediatedExecutor(snapshot, CallableExecutor((TOOL,), {TOOL.id: write}))
    run = session(snapshot)
    result = executor.execute(run, CallRequest("a", TOOL.id, {}))
    assert result.feedback.event.outcome.status == OutcomeStatus.UNCERTAIN
    assert not executor.execute(run, CallRequest("retry", TOOL.id, {})).dispatched
    assert called == [1] and not run.before_finish().allowed


@pytest.mark.parametrize(
    "error,status",
    [(ToolFailed("failed"), OutcomeStatus.FAILED), (KeyboardInterrupt(), OutcomeStatus.UNCERTAIN)],
)
def test_known_failure_and_cancellation_keep_the_actual_attempt(error, status):
    snapshot = configuration()

    def call():
        raise error

    run = session(snapshot)
    executor = MediatedExecutor(snapshot, CallableExecutor((TOOL,), {TOOL.id: call}))
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            executor.execute(run, CallRequest("a", TOOL.id, {}))
    else:
        executor.execute(run, CallRequest("a", TOOL.id, {}))
    assert run.history[0].outcome.status == status
    assert not run.before_finish().allowed


def test_missing_or_mismatched_binding_is_a_configuration_error():
    snapshot = configuration()
    for bindings in ((), (ToolBinding(TOOL.id, TOOL.parameters, Primitive.STRING),)):
        with pytest.raises(ConfigurationError, match="bindings"):
            MediatedExecutor(
                snapshot, SimpleNamespace(bindings=bindings, execute=lambda *args: None)
            )


def test_invalid_return_is_recorded_and_blocks_completion():
    snapshot = configuration()
    run = session(snapshot)
    executor = MediatedExecutor(snapshot, CallableExecutor((TOOL,), {TOOL.id: lambda: object()}))
    result = executor.execute(run, CallRequest("a", TOOL.id, {}))
    assert result.feedback.event.outcome.status == OutcomeStatus.INVALID
    assert len(run.history) == 1 and not run.before_finish().allowed
