from dataclasses import replace

import pytest

from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.options import ActionIndex, next_options
from soteria.interfaces.tools import ToolDefinition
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
from soteria.language.values import freeze

TOOL = ToolDefinition("app.call", RecordType((("x", Primitive.INT),)), Primitive.INT)


def machine():
    return PlanMachine(
        PlanDefinition(
            "app.plan",
            "start",
            (
                State(
                    "start",
                    (
                        Transition("a", "done", action=Call(TOOL.id, (Binding("x", literal(1)),))),
                        Transition("b", "done", action=Call(TOOL.id, (Binding("x", literal(1)),))),
                        Transition("c", "done", action=Call(TOOL.id, (Binding("x", literal(2)),))),
                    ),
                    ChoiceMode.NONDETERMINISTIC,
                ),
                State("done", terminal=Terminal.ACCEPT),
            ),
        ),
        {TOOL.id: TOOL},
    )


def test_grouping_preserves_every_distinct_argument_and_all_matching_routes():
    value = machine()
    frontier = value.start({})
    options = next_options(value, frontier)
    assert len(options.actions) == 2 and not options.unresolved
    assert options.actions[0].arguments == freeze({"x": 1})
    assert options.actions[0].alternatives == 2
    assert options.actions[0].routes == (("start", "a"), ("start", "b"))
    assert frontier == value.start({})  # Rendering does not advance the machine.


def test_action_ids_are_stable_while_current_and_never_recycled():
    value = machine()
    options = next_options(value, value.start({})).actions
    index = ActionIndex()
    first = index.update(options)
    assert index.update(options) == first
    index.update(options[1:])
    with pytest.raises(TrackingError, match="current"):
        index.get(first[0].id)
    again = index.update(options)
    assert again[0].id != first[0].id
    assert again[1].id == first[1].id


def test_missing_guards_do_not_become_action_suggestions():
    value = machine()
    plan = replace(
        value.plan,
        parameters=RecordType((("ready", Primitive.BOOL),)),
        states=(
            replace(
                value.plan.states[0],
                transitions=(
                    replace(value.plan.states[0].transitions[0], guard=Variable("ready")),
                ),
            ),
            value.plan.states[1],
        ),
    )
    value = PlanMachine(plan, {TOOL.id: TOOL})
    config = replace(value.start({"ready": True})[0], bindings=freeze({}))
    options = next_options(value, (config,))
    assert not options.actions
    assert options.unresolved[0].missing == ("ready",)


def test_enabled_pure_routes_alongside_calls_are_not_falsely_unresolved():
    value = machine()
    plan = replace(
        value.plan,
        states=(
            replace(
                value.plan.states[0],
                transitions=(value.plan.states[0].transitions[0], Transition("route", "later")),
            ),
            State("later", (replace(value.plan.states[0].transitions[2], id="later_call"),)),
            value.plan.states[1],
        ),
    )
    value = PlanMachine(plan, {TOOL.id: TOOL})
    options = next_options(value, value.start({}))
    assert len(options.actions) == 2
    assert not options.unresolved
