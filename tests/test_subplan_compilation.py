from dataclasses import replace

import pytest

from soteria.guidance.machine import PlanMachine
from soteria.guidance.tracker import FrontierTracker
from soteria.interfaces.tools import Effects, ToolDefinition
from soteria.language.compilation import CompilationError, compile_plan
from soteria.language.expressions import Field, Operation, Operator, Variable, literal
from soteria.language.plans import (
    Binding,
    Call,
    Invoke,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome

TOOL = ToolDefinition("app.read", RecordType(), Primitive.INT, effects=Effects((), ()))
CHILD = PlanDefinition(
    "app.child",
    "read",
    (
        State("read", (Transition("read", "done", action=Call(TOOL.id, bind="x")),)),
        State("done", terminal=Terminal.ACCEPT, output=Variable("x")),
    ),
    variables=RecordType((("x", Primitive.INT),)),
    result=Primitive.INT,
)
ROOT = PlanDefinition(
    "app.root",
    "first",
    (
        State("first", (Transition("one", "second", action=Invoke(CHILD.id, bind="x")),)),
        State("second", (Transition("two", "done", action=Invoke(CHILD.id, bind="y")),)),
        State("done", terminal=Terminal.ACCEPT, output=Variable("x")),
    ),
    variables=RecordType((("x", Primitive.INT), ("y", Primitive.INT))),
    result=Primitive.INT,
)


def test_repeated_invocations_have_distinct_scopes_and_need_distinct_actual_calls():
    compiled = compile_plan(ROOT, {TOOL.id: TOOL}, {CHILD.id: CHILD})
    assert {scope.invocation for scope in compiled.scopes} == {(), ("one",), ("two",)}
    inner_names = [dict(scope.variables)["x"] for scope in compiled.scopes if scope.invocation]
    assert len(set(inner_names)) == 2 and "x" not in inner_names
    tracker = FrontierTracker(PlanMachine(compiled.plan, {TOOL.id: TOOL}), {})
    for index, value in ((1, 7), (2, 8)):
        request = CallRequest(f"read-{index}", TOOL.id, {})
        tracker.commit(
            tracker.prepare(request),
            CallEvent(index, request, ToolOutcome(OutcomeStatus.SUCCESS, value)),
        )
        assert bool(tracker.completion().witnesses) is (index == 2)
    witness = tracker.completion().witnesses[0]
    assert witness.output == 7  # Child's second local x did not overwrite caller's x.
    assert [step.call_id for step in witness.configuration.path if step.call_id] == [
        "read-1",
        "read-2",
    ]
    assert compiled.origin(witness.configuration.state).invocation == ()


def test_failed_child_contract_does_not_return_or_become_an_ordinary_halt():
    child = replace(CHILD, contract=PlanContract(ensures=literal(False)))
    compiled = compile_plan(ROOT, {TOOL.id: TOOL}, {CHILD.id: child})
    tracker = FrontierTracker(PlanMachine(compiled.plan, {TOOL.id: TOOL}), {})
    request = CallRequest("read", TOOL.id, {})
    tracker.commit(
        tracker.prepare(request), CallEvent(1, request, ToolOutcome(OutcomeStatus.SUCCESS, 7))
    )
    assert not tracker.completion().witnesses
    assert "ensures failed" in tracker.completion().issues[0]
    assert len(tracker.history) == 1


def test_halted_child_never_returns_to_the_parent_continuation():
    child = replace(CHILD, entry="halt", states=(State("halt", terminal=Terminal.HALT),))
    compiled = compile_plan(ROOT, {TOOL.id: TOOL}, {CHILD.id: child})
    tracker = FrontierTracker(PlanMachine(compiled.plan, {TOOL.id: TOOL}), {})
    assert not tracker.completion().witnesses
    states = {state.id: state for state in compiled.plan.states}
    assert all(
        states[config.state].terminal == Terminal.HALT for config in tracker.state.configurations
    )
    assert all(
        compiled.origin(config.state).invocation == ("one",)
        for config in tracker.state.configurations
    )


def test_compilation_limit_never_admits_a_partial_graph():
    with pytest.raises(CompilationError, match="limit"):
        compile_plan(ROOT, {TOOL.id: TOOL}, {CHILD.id: CHILD}, state_limit=3)


def test_parameter_snapshots_contracts_and_parent_updates_keep_their_scopes():
    child = PlanDefinition(
        "app.echo",
        "done",
        (State("done", terminal=Terminal.ACCEPT, output=Variable("x")),),
        parameters=RecordType((("x", Primitive.INT),)),
        result=Primitive.INT,
        contract=PlanContract(
            requires=Operation(Operator.GT, (Field(Variable("args"), "x"), literal(0))),
            ensures=Operation(Operator.EQ, (Variable("result"), Field(Variable("args"), "x"))),
        ),
    )
    root = PlanDefinition(
        "app.parent",
        "start",
        (
            State(
                "start",
                (
                    Transition(
                        "invoke",
                        "done",
                        action=Invoke(child.id, (Binding("x", Variable("x")),), "y"),
                        updates=(
                            Binding("y", Operation(Operator.ADD, (Variable("y"), literal(1)))),
                        ),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("y")),
        ),
        parameters=RecordType((("x", Primitive.INT),)),
        variables=RecordType((("y", Primitive.INT),)),
        result=Primitive.INT,
    )
    compiled = compile_plan(root, {}, {child.id: child})
    valid = FrontierTracker(PlanMachine(compiled.plan, {}), {"x": 7}).completion()
    assert valid.witnesses[0].output == 8
    invalid = FrontierTracker(PlanMachine(compiled.plan, {}), {"x": -1}).completion()
    assert not invalid.witnesses and "requires failed" in invalid.issues[0]


def test_return_contract_uses_original_arguments_after_world_observations_expire():
    read = replace(TOOL, effects=Effects(("data",), ()))
    write = ToolDefinition(
        "app.write", RecordType(), Primitive.UNIT, effects=Effects((), ("data",))
    )
    child = PlanDefinition(
        "app.change",
        "write",
        (
            State("write", (Transition("write", "done", action=Call(write.id)),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=RecordType((("x", Primitive.INT),)),
        contract=PlanContract(
            ensures=Operation(Operator.EQ, (Field(Variable("args"), "x"), literal(7)))
        ),
    )
    root = PlanDefinition(
        "app.snapshot",
        "read",
        (
            State("read", (Transition("read", "invoke", action=Call(read.id, bind="x")),)),
            State(
                "invoke",
                (
                    Transition(
                        "change", "done", action=Invoke(child.id, (Binding("x", Variable("x")),))
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.INT),)),
    )
    tools = {tool.id: tool for tool in (read, write)}
    compiled = compile_plan(root, tools, {child.id: child})
    machine = PlanMachine(compiled.plan, tools, argument_snapshots=compiled.argument_snapshots)
    tracker = FrontierTracker(machine, {})
    for index, tool, value in ((1, read, 7), (2, write, None)):
        request = CallRequest(str(index), tool.id, {})
        tracker.commit(
            tracker.prepare(request),
            CallEvent(index, request, ToolOutcome(OutcomeStatus.SUCCESS, value)),
        )
    completion = tracker.completion()
    assert completion.witnesses and not completion.issues
    bindings = completion.witnesses[0].configuration.bindings
    assert "x" not in bindings  # The world observation itself was still invalidated.
    assert all(name in bindings for name in compiled.argument_snapshots)
