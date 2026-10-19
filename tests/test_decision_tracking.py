from dataclasses import replace

import pytest
from test_decision_validation import PLAN, SPEC
from test_session import READ, WRITE

from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.tracker import FrontierTracker, TrackingCoverage
from soteria.language.compilation import compile_plan
from soteria.language.expressions import Variable, literal
from soteria.language.plans import (
    Binding,
    Call,
    ChoiceMode,
    Decide,
    Invoke,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.runtime.decisions import (
    DecisionBinding,
    decision_binding_data,
    decision_binding_from_data,
)
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome


def decision(identifier="choice", result=7, minimum=3):
    return DecisionBinding(identifier, SPEC.id, {"minimum": minimum}, result)


def test_invalid_or_unmatched_decisions_leave_progress_unchanged():
    tracker = FrontierTracker(PlanMachine(PLAN, {}), {})
    original = tracker.state
    for binding in (decision(result=2), decision(result=True), decision(minimum=10, result=11)):
        with pytest.raises(TrackingError):
            tracker.record_decision(binding)
        assert tracker.state == original and not tracker.history
    tracker.record_decision(decision())
    witness = tracker.completion().witnesses[0]
    assert witness.output == 7
    assert witness.configuration.path[-1].decision_id == "choice"
    assert witness.configuration.path[-1].call_id is None
    assert not tracker.history
    assert decision_binding_from_data(decision_binding_data(decision())) == decision()


def test_one_decision_advances_all_matching_alternatives_but_not_a_repeated_step():
    action = PLAN.states[0].transitions[0].action
    plan = replace(
        PLAN,
        states=(
            State(
                "choose",
                (
                    Transition("left", "repeat", action=action),
                    Transition("right", "other", action=action),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("repeat", (Transition("again", "done", action=action),)),
            State("other", (Transition("other_again", "done", action=action),)),
            PLAN.states[1],
        ),
    )
    tracker = FrontierTracker(PlanMachine(plan, {}), {})
    first = tracker.record_decision(decision())
    assert {config.state for config in first.configurations} == {"repeat", "other"}
    assert not tracker.completion().witnesses
    assert tracker.record_decision(decision()) == first
    with pytest.raises(TrackingError, match="different data"):
        tracker.record_decision(decision(result=8))
    tracker.record_decision(decision("second", 8))
    assert tracker.completion().witnesses[0].output == 8


def test_scoped_subplans_remap_decision_arguments_and_return_bindings():
    child = replace(
        PLAN,
        parameters=RecordType((("lower", Primitive.INT),)),
        states=(
            State(
                "choose",
                (
                    Transition(
                        "choose",
                        "done",
                        action=Decide(SPEC, (Binding("minimum", Variable("lower")),), "selection"),
                    ),
                ),
            ),
            PLAN.states[1],
        ),
    )
    parent = PlanDefinition(
        "app.parent",
        "invoke",
        (
            State(
                "invoke",
                (
                    Transition(
                        "invoke",
                        "done",
                        action=Invoke(child.id, (Binding("lower", literal(5)),), "answer"),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("answer")),
        ),
        variables=RecordType((("answer", Primitive.INT),)),
        result=Primitive.INT,
    )
    compiled = compile_plan(parent, {}, {child.id: child})
    tracker = FrontierTracker(
        PlanMachine(compiled.plan, {}, argument_snapshots=compiled.argument_snapshots), {}
    )
    tracker.record_decision(decision(minimum=5))
    assert tracker.completion().witnesses[0].output == 7


def test_decision_output_retains_input_freshness_without_becoming_a_tool_result():
    plan = replace(
        PLAN,
        entry="read",
        variables=RecordType((("lower", Primitive.INT), ("selection", Primitive.INT))),
        states=(
            State("read", (Transition("read", "choose", action=Call(READ.id, bind="lower")),)),
            State(
                "choose",
                (
                    Transition(
                        "choose",
                        "write",
                        action=Decide(SPEC, (Binding("minimum", Variable("lower")),), "selection"),
                    ),
                ),
            ),
            State("write", (Transition("write", "done", action=Call(WRITE.id)),)),
            PLAN.states[1],
        ),
    )
    tracker = FrontierTracker(PlanMachine(plan, {READ.id: READ, WRITE.id: WRITE}), {})
    request = CallRequest("read", READ.id, {})
    tracker.commit(
        tracker.prepare(request), CallEvent(1, request, ToolOutcome(OutcomeStatus.SUCCESS, 3))
    )
    tracker.record_decision(decision())
    assert tracker.state.configurations[0].observations["selection"] == ("read",)
    request = CallRequest("write", WRITE.id, {})
    tracker.commit(
        tracker.prepare(request), CallEvent(2, request, ToolOutcome(OutcomeStatus.SUCCESS))
    )
    assert not tracker.completion().witnesses
    assert "selection" not in tracker.state.configurations[0].bindings
    assert len(tracker.history) == 2


def test_decision_frontier_limit_is_explicit_and_does_not_yield_partial_acceptance():
    action = PLAN.states[0].transitions[0].action
    plan = replace(
        PLAN,
        states=(
            State(
                "choose",
                (Transition("a", "done", action=action), Transition("b", "other", action=action)),
                ChoiceMode.NONDETERMINISTIC,
            ),
            PLAN.states[1],
            State("other", terminal=Terminal.ACCEPT, output=Variable("selection")),
        ),
    )
    tracker = FrontierTracker(PlanMachine(plan, {}, limit=1), {})
    tracker.record_decision(decision())
    assert tracker.state.coverage == TrackingCoverage.INCOMPLETE
    assert not tracker.completion().witnesses
