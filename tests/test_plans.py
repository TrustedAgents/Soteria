from dataclasses import replace

import pytest

from soteria.language.expressions import Operation, Operator, Variable, literal
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import (
    Binding,
    Call,
    ChoiceMode,
    PlanDefinition,
    State,
    Terminal,
    Transition,
    evaluate_guards,
)
from soteria.language.types import Primitive, SequenceType
from soteria.language.values import fingerprint


def test_choice_and_ordered_guards_have_distinct_meaning():
    transitions = (Transition("a", "done"), Transition("b", "done"))
    ordered = State("start", transitions)
    choice = replace(ordered, mode=ChoiceMode.NONDETERMINISTIC)
    assert [g.value for g in evaluate_guards(ordered, {}, {})] == [True, False]
    assert [g.value for g in evaluate_guards(choice, {}, {})] == [True, True]


def test_unknown_prior_guard_does_not_select_later_ordered_branch():
    state = State("start", (Transition("a", "done", Variable("flag")), Transition("b", "done")))
    results = evaluate_guards(state, {}, {"flag": Primitive.BOOL})
    assert all(not result.known for result in results)
    assert all(not result.is_true for result in results)


def test_mutation_cannot_change_plan_structure():
    transitions = [Transition("a", "done")]
    states = [State("start", transitions), State("done", terminal=Terminal.ACCEPT)]
    plan = PlanDefinition("sample.plan", "start", states)
    before = fingerprint(plan_data(plan))
    transitions.append(Transition("b", "done"))
    states.clear()
    assert fingerprint(plan_data(plan)) == before


def test_plan_fingerprint_includes_choice_semantics():
    start = State("start", (Transition("a", "done"), Transition("b", "done")))
    plan = PlanDefinition("sample.plan", "start", (start, State("done", terminal=Terminal.ACCEPT)))
    changed = replace(
        plan, states=(replace(start, mode=ChoiceMode.NONDETERMINISTIC), plan.states[1])
    )
    assert fingerprint(plan_data(plan)) != fingerprint(plan_data(changed))
    assert fingerprint(plan_data(plan)) == fingerprint(
        plan_data(replace(plan, states=plan.states[::-1]))
    )


def test_malformed_graph_objects_reject_invalid_shapes():
    with pytest.raises(ValueError, match="Terminal"):
        State("done", (Transition("bad", "done"),), terminal=Terminal.ACCEPT)
    with pytest.raises(TypeError, match="branch"):
        State("start", mode="random")
    with pytest.raises(TypeError, match="Unsupported"):
        Transition("bad", "done", action=object())
    with pytest.raises(ValueError, match="Duplicate"):
        Call("sample.tool", (Binding("x", literal(1)), Binding("x", literal(2))))


def test_ordered_guards_do_not_evaluate_after_a_selected_branch():
    bad_guard = Operation(
        Operator.EQ,
        (
            Operation(Operator.AT, (literal([], SequenceType(Primitive.INT)), literal(0))),
            literal(1),
        ),
    )
    state = State("start", (Transition("first", "done"), Transition("bad", "done", bad_guard)))
    assert [(r.value, r.error) for r in evaluate_guards(state, {}, {})] == [
        (True, None),
        (False, None),
    ]
    choice = replace(state, mode=ChoiceMode.NONDETERMINISTIC)
    assert evaluate_guards(choice, {}, {})[1].error
