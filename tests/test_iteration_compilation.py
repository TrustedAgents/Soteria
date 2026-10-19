from dataclasses import replace

import pytest
from test_iteration_validation import BODY, INTS, batch

from soteria.guidance.machine import PlanMachine
from soteria.guidance.tracker import FrontierTracker
from soteria.interfaces.tools import Effects, ToolDefinition
from soteria.language.compilation import CompilationError, compile_plan
from soteria.language.expressions import Operation, Operator, Variable
from soteria.language.plans import (
    Binding,
    Call,
    ForEach,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.runtime.events import Alignment, CallEvent, CallRequest, OutcomeStatus, ToolOutcome

TOOL = ToolDefinition(
    "batch.read", RecordType((("value", Primitive.INT),)), Primitive.INT, effects=Effects((), ())
)
CALL_BODY = replace(
    BODY,
    entry="read",
    states=(
        State(
            "read",
            (
                Transition(
                    "read",
                    "done",
                    action=Call(TOOL.id, (Binding("value", Variable("value")),), "answer"),
                ),
            ),
        ),
        State("done", terminal=Terminal.ACCEPT, output=Variable("answer")),
    ),
    variables=RecordType((("answer", Primitive.INT),)),
)


def tracker_for(plan, bindings, body=BODY, extra_plans=(), tools=()):
    tools = {tool.id: tool for tool in (TOOL, *tools)}
    compiled = compile_plan(plan, tools, {plan.id: plan for plan in (body, *extra_plans)})
    return compiled, FrontierTracker(
        PlanMachine(compiled.plan, tools, argument_snapshots=compiled.argument_snapshots), bindings
    )


def call(tracker, identifier, value=7, status=OutcomeStatus.SUCCESS, alignment=Alignment.AUTO):
    request = CallRequest(identifier, TOOL.id, {"value": 7}, alignment)
    return tracker.commit(
        tracker.prepare(request),
        CallEvent(
            len(tracker.history) + 1,
            request,
            ToolOutcome(status, value if status == OutcomeStatus.SUCCESS else None),
        ),
    )


@pytest.mark.parametrize("values", [(), (7,), (7, 7), (3, 1, 3)])
def test_pure_iteration_preserves_order_multiplicity_and_indices(values):
    indexed = replace(
        BODY, states=(State("done", terminal=Terminal.ACCEPT, output=Variable("position")),)
    )
    _, tracker = tracker_for(batch(max_items=3), {"values": values})
    assert tracker.completion().witnesses[0].output == values
    _, tracker = tracker_for(batch(max_items=3), {"values": values}, indexed)
    assert tracker.completion().witnesses[0].output == tuple(range(len(values)))


def test_duplicate_occurrences_need_distinct_successful_events_and_return_together():
    compiled, tracker = tracker_for(batch(max_items=2), {"values": (7, 7)}, CALL_BODY)
    invocations = {scope.invocation for scope in compiled.scopes if scope.invocation}
    assert invocations == {("iterate", "occurrence_0"), ("iterate", "occurrence_1")}
    call(tracker, "off", alignment=Alignment.OFF_PLAN)
    call(tracker, "failed", status=OutcomeStatus.FAILED)
    assert not tracker.completion().witnesses
    call(tracker, "first", value=10)
    assert not tracker.completion().witnesses
    assert all("answers" not in config.bindings for config in tracker.state.configurations)
    call(tracker, "second", value=20)
    witness = tracker.completion().witnesses[0]
    assert witness.output == (10, 20)
    assert [step.call_id for step in witness.configuration.path if step.call_id] == [
        "first",
        "second",
    ]
    assert len(tracker.history) == 4


def test_bounds_reject_whole_collection_before_executing_a_prefix():
    _, tracker = tracker_for(batch(max_items=1), {"values": (7, 7)}, CALL_BODY)
    assert not tracker.completion().witnesses
    assert "iteration_bound failed" in tracker.completion().issues[0]
    assert not tracker.prepare(CallRequest("extra", TOOL.id, {"value": 7})).matches.candidates
    _, empty = tracker_for(batch(max_items=0), {"values": ()})
    assert empty.completion().witnesses[0].output == ()
    with pytest.raises(CompilationError, match="state limit"):
        compile_plan(batch(max_items=1000000), {}, {BODY.id: BODY}, state_limit=20)


def test_halt_inside_collection_never_returns_partial_results():
    body = replace(BODY, states=(State("done", terminal=Terminal.HALT),))
    _, tracker = tracker_for(batch(max_items=3), {"values": (7, 7)}, body)
    assert not tracker.completion().witnesses
    assert not tracker.completion().issues


def test_nested_iterations_use_distinct_invocations_and_parent_updates_run_once():
    inner = batch(max_items=2)
    root = PlanDefinition(
        "nested.run",
        "start",
        (
            State(
                "start",
                (
                    Transition(
                        "outer",
                        "done",
                        action=ForEach(
                            inner.id,
                            Variable("groups"),
                            (Binding("values", Variable("item")),),
                            bind="out",
                            max_items=2,
                        ),
                        updates=(Binding("size", Operation(Operator.LENGTH, (Variable("out"),))),),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("size")),
        ),
        parameters=RecordType((("groups", SequenceType(INTS)),)),
        variables=RecordType((("out", SequenceType(INTS)), ("size", Primitive.INT))),
        result=Primitive.INT,
    )
    compiled, tracker = tracker_for(root, {"groups": ((7, 7), (8,))}, extra_plans=(inner,))
    assert tracker.completion().witnesses[0].output == 2
    assert len({scope.invocation for scope in compiled.scopes}) == len(compiled.scopes) == 7


def test_changed_source_observation_is_not_silently_reused_by_later_iterations():
    read = ToolDefinition("batch.list", RecordType(), INTS, effects=Effects(("items",), ()))
    write = replace(TOOL, effects=Effects((), ("items",)))
    plan = batch(max_items=2)
    plan = replace(
        plan,
        entry="fetch",
        parameters=RecordType(),
        variables=RecordType((("values", INTS), ("answers", INTS))),
        states=(
            State("fetch", (Transition("fetch", "start", action=Call(read.id, bind="values")),)),
            *plan.states,
        ),
    )
    _, tracker = tracker_for(plan, {}, CALL_BODY, tools=(read, write))
    request = CallRequest("list", read.id, {})
    tracker.commit(
        tracker.prepare(request), CallEvent(1, request, ToolOutcome(OutcomeStatus.SUCCESS, (7, 7)))
    )
    call(tracker, "write")
    assert not tracker.completion().witnesses
    assert not tracker.prepare(CallRequest("again", TOOL.id, {"value": 7})).matches.candidates
