from dataclasses import replace

import pytest

from soteria.interfaces.tools import Effects, ToolDefinition
from soteria.language.expressions import Variable, literal
from soteria.language.plans import (
    Binding,
    Call,
    ChoiceMode,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.language.validation import PlanValidationError, validate_plan

TOOL = ToolDefinition(
    "sample.lookup", RecordType((("id", Primitive.INT),)), Primitive.INT, effects=Effects((), ())
)


def valid_plan():
    return PlanDefinition(
        "sample.plan",
        "start",
        (
            State(
                "start",
                (
                    Transition(
                        "lookup",
                        "done",
                        action=Call(TOOL.id, (Binding("id", Variable("id")),), "answer"),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("answer")),
        ),
        parameters=RecordType((("id", Primitive.INT),)),
        variables=RecordType((("answer", Primitive.INT),)),
        result=Primitive.INT,
    )


def codes(plan, tools=None):
    with pytest.raises(PlanValidationError) as caught:
        validate_plan(plan, {TOOL.id: TOOL} if tools is None else tools)
    return {item.code for item in caught.value.diagnostics}


def test_valid_call_binding_and_output():
    analysis = validate_plan(valid_plan(), {TOOL.id: TOOL})
    assert analysis.order == ("start", "done")
    assert dict(analysis.available)["done"] == {"id", "answer"}


def test_missing_result_on_one_path_is_not_hidden_by_another():
    plan = valid_plan()
    start = replace(
        plan.states[0],
        mode=ChoiceMode.NONDETERMINISTIC,
        transitions=plan.states[0].transitions + (Transition("skip", "done"),),
    )
    assert "unbound_variable" in codes(replace(plan, states=(start, plan.states[1])))


def test_branch_specific_values_are_definitely_bound_if_every_path_assigns():
    plan = valid_plan()
    start = replace(
        plan.states[0],
        mode=ChoiceMode.NONDETERMINISTIC,
        transitions=(
            Transition("one", "done", updates=(Binding("answer", literal(1)),)),
            Transition("two", "done", updates=(Binding("answer", literal(2)),)),
        ),
    )
    assert dict(validate_plan(replace(plan, states=(start, plan.states[1])), {}).available)[
        "done"
    ] == {"id", "answer"}


def test_updates_are_sequential_and_cannot_overwrite_inputs():
    plan = valid_plan()
    call = plan.states[0].transitions[0]
    start = replace(
        plan.states[0], transitions=(replace(call, updates=(Binding("id", literal(2)),)),)
    )
    assert "invalid_binding" in codes(replace(plan, states=(start, plan.states[1])))


@pytest.mark.parametrize(
    "mutate,expected",
    [
        (lambda p: replace(p, entry="missing"), "missing_entry"),
        (lambda p: replace(p, states=p.states + (p.states[1],)), "duplicate_state"),
        (lambda p: replace(p, states=(State("start"), p.states[1])), "dead_end"),
        (
            lambda p: replace(
                p, states=(State("start", (Transition("loop", "start"),)), p.states[1])
            ),
            "cycle",
        ),
        (
            lambda p: replace(
                p, states=(State("start", (Transition("missing", "absent"),)), p.states[1])
            ),
            "missing_target",
        ),
        (
            lambda p: replace(p, states=p.states + (State("unused", terminal=Terminal.HALT),)),
            "unreachable",
        ),
        (lambda p: replace(p, variables=p.parameters), "duplicate_variable"),
    ],
)
def test_structural_errors_have_stable_codes(mutate, expected):
    assert expected in codes(mutate(valid_plan()))


def test_unknown_tool_and_wrong_argument_type_are_rejected():
    plan = valid_plan()
    assert "unknown_tool" in codes(plan, {})
    transition = replace(
        plan.states[0].transitions[0],
        action=Call(TOOL.id, (Binding("id", literal(True)),), "answer"),
    )
    assert "type_mismatch" in codes(
        replace(plan, states=(State("start", (transition,)), plan.states[1]))
    )


def test_wrong_arity_and_unbound_guard_are_rejected():
    plan = valid_plan()
    transition = replace(plan.states[0].transitions[0], action=Call(TOOL.id, bind="answer"))
    assert "call_signature" in codes(
        replace(plan, states=(State("start", (transition,)), plan.states[1]))
    )
    transition = replace(transition, guard=Variable("never_declared"))
    assert "invalid_expression" in codes(
        replace(plan, states=(State("start", (transition,)), plan.states[1]))
    )


def test_terminal_output_type_is_checked_without_policies():
    plan = valid_plan()
    assert "type_mismatch" in codes(
        replace(plan, states=(plan.states[0], replace(plan.states[1], output=literal(False))))
    )


def test_multiple_edges_to_same_state_remain_separate_for_definite_assignment():
    plan = valid_plan()
    start = plan.states[0]
    duplicate = replace(start.transitions[0], target="done")
    assert "duplicate_transition" in codes(
        replace(
            plan,
            states=(
                replace(start, transitions=(duplicate, duplicate)),
                plan.states[1],
            ),
        )
    )


def test_updates_can_use_the_result_and_earlier_updates():
    plan = valid_plan()
    transition = replace(
        plan.states[0].transitions[0],
        updates=(
            Binding("copy", Variable("answer")),
            Binding("answer", Variable("copy")),
        ),
    )
    updated = replace(
        plan,
        variables=RecordType((("answer", Primitive.INT), ("copy", Primitive.INT))),
        states=(State("start", (transition,)), plan.states[1]),
    )
    assert dict(validate_plan(updated, {TOOL.id: TOOL}).available)["done"] == {
        "id",
        "answer",
        "copy",
    }
