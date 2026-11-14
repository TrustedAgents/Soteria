from dataclasses import replace

import pytest

from soteria.guidance.machine import PlanMachine, TrackingError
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

LOOKUP = ToolDefinition(
    "sample.lookup", RecordType((("id", Primitive.INT),)), Primitive.INT, effects=Effects((), ())
)
EMAIL = ToolDefinition(
    "sample.email", RecordType((("id", Primitive.INT),)), Primitive.UNIT, effects=Effects((), ())
)
SMS = replace(EMAIL, id="sample.sms")
TOOLS = {tool.id: tool for tool in (LOOKUP, EMAIL, SMS)}


def contact_plan():
    lookup = Call(LOOKUP.id, (Binding("id", Variable("id")),), "found")
    return PlanDefinition(
        "sample.contact",
        "start",
        (
            State(
                "start",
                (
                    Transition("lookup_email", "email", action=lookup),
                    Transition("lookup_sms", "sms", action=lookup),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State(
                "email",
                (
                    Transition(
                        "email", "done", action=Call(EMAIL.id, (Binding("id", Variable("found")),))
                    ),
                ),
            ),
            State(
                "sms",
                (
                    Transition(
                        "sms", "done", action=Call(SMS.id, (Binding("id", Variable("found")),))
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=RecordType((("id", Primitive.INT),)),
        variables=RecordType((("found", Primitive.INT),)),
    )


def test_one_observation_produces_all_matching_successors():
    machine = PlanMachine(contact_plan(), TOOLS)
    frontier = machine.start({"id": 7})
    assert not machine.match(frontier, LOOKUP.id, {"id": 8}).candidates
    matches = machine.match(frontier, LOOKUP.id, {"id": 7})
    assert len(matches.candidates) == 2
    successors = machine.close(
        machine.advance(candidate, 7, "call-1") for candidate in matches.candidates
    )
    assert {config.state for config in successors} == {"email", "sms"}
    email = machine.match(successors, EMAIL.id, {"id": 7})
    assert len(email.candidates) == 1
    done = machine.advance(email.candidates[0], None, "call-2")
    assert machine.accepted(done) is None
    assert [step.call_id for step in done.path] == ["call-1", "call-2"]


def test_alternatives_at_same_node_keep_different_bindings():
    plan = PlanDefinition(
        "sample.choice",
        "start",
        (
            State(
                "start",
                (
                    Transition("one", "done", updates=(Binding("x", literal(1)),)),
                    Transition("two", "done", updates=(Binding("x", literal(2)),)),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("x")),
        ),
        variables=RecordType((("x", Primitive.INT),)),
        result=Primitive.INT,
    )
    machine = PlanMachine(plan, {})
    frontier = machine.start({})
    assert {machine.accepted(config) for config in frontier} == {1, 2}


def test_equivalent_pure_paths_merge_without_losing_a_witness():
    plan = PlanDefinition(
        "sample.choice",
        "start",
        (
            State(
                "start",
                (Transition("one", "done"), Transition("two", "done")),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
    )
    frontier = PlanMachine(plan, {}).start({})
    assert len(frontier) == 1
    assert len(frontier[0].path) == 1


def test_invalidation_preserves_completed_path_but_prevents_stale_matching():
    machine = PlanMachine(contact_plan(), TOOLS)
    matches = machine.match(machine.start({"id": 7}), LOOKUP.id, {"id": 7})
    frontier = tuple(machine.advance(candidate, 7, "lookup-1") for candidate in matches.candidates)
    invalidated = machine.invalidate(frontier, {"lookup-1"})
    matches = machine.match(invalidated, EMAIL.id, {"id": 7})
    assert not matches.candidates
    assert matches.unresolved
    assert all(config.path for config in invalidated)
    assert all("found" not in config.bindings for config in invalidated)


def test_resource_limit_and_bad_results_never_silently_succeed():
    plan = contact_plan()
    machine = PlanMachine(plan, TOOLS)
    candidates = machine.match(machine.start({"id": 7}), LOOKUP.id, {"id": 7}).candidates
    with pytest.raises(TrackingError, match="schema"):
        machine.advance(candidates[0], True, "bad")
    with pytest.raises(TrackingError) as caught:
        PlanMachine(plan, TOOLS, limit=1).close(machine.advance(c, 7, "lookup") for c in candidates)
    assert caught.value.code == "limit"


def test_identical_successive_calls_need_separate_observations():
    action = Call(LOOKUP.id, (Binding("id", literal(7)),))
    plan = PlanDefinition(
        "sample.repeated",
        "start",
        (
            State("start", (Transition("first", "second", action=action),)),
            State("second", (Transition("second", "done", action=action),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
    )
    machine = PlanMachine(plan, TOOLS)
    first = machine.match(machine.start({}), LOOKUP.id, {"id": 7}).candidates[0]
    frontier = machine.close((machine.advance(first, 7, "one"),))
    assert frontier[0].state == "second"
    with pytest.raises(TrackingError):
        machine.accepted(frontier[0])
    second = machine.match(frontier, LOOKUP.id, {"id": 7}).candidates[0]
    done = machine.advance(second, 7, "two")
    assert [step.call_id for step in done.path] == ["one", "two"]
    assert machine.accepted(done) is None


def test_pure_update_with_stale_input_remains_unresolved():
    plan = PlanDefinition(
        "sample.copy",
        "start",
        (
            State(
                "start",
                (
                    Transition(
                        "read", "copy", action=Call(LOOKUP.id, (Binding("id", literal(7)),), "x")
                    ),
                ),
            ),
            State("copy", (Transition("copy", "done", updates=(Binding("y", Variable("x")),)),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("y")),
        ),
        variables=RecordType((("x", Primitive.INT), ("y", Primitive.INT))),
        result=Primitive.INT,
    )
    machine = PlanMachine(plan, TOOLS)
    candidate = machine.match(machine.start({}), LOOKUP.id, {"id": 7}).candidates[0]
    config = machine.advance(candidate, 7, "read")
    frontier = machine.close(machine.invalidate((config,), {"read"}))
    assert frontier[0].state == "copy"
    # No observable call exists behind the unresolved copy: a lookup is a
    # deviation, not a possible alignment with this terminal continuation.
    assert not machine.match(frontier, LOOKUP.id, {"id": 7}).unresolved


def test_invalid_pure_update_is_an_error_not_missing_evidence():
    from soteria.language.expressions import Operation, Operator
    from soteria.language.types import SequenceType

    invalid = Operation(Operator.AT, (literal((), SequenceType(Primitive.INT)), literal(0)))
    plan = PlanDefinition(
        "sample.invalid_update",
        "start",
        (
            State("start", (Transition("copy", "done", updates=(Binding("x", invalid),)),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.INT),)),
    )
    with pytest.raises(TrackingError) as caught:
        PlanMachine(plan, {}).start({})
    assert caught.value.code == "expression_error"
