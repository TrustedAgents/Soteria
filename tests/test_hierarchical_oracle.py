"""Compare source-path enumeration with compiled frontiers after every prefix."""

from dataclasses import replace

import pytest
from source_path_oracle import enumerate_source, expected, replay

from soteria import Effects, ToolDefinition
from soteria.authoring import (
    Binding,
    Call,
    ChoiceMode,
    Decide,
    DecisionSpec,
    ForEach,
    Invoke,
    PlanDefinition,
    Primitive,
    RecordType,
    SequenceType,
    State,
    Terminal,
    Transition,
    Variable,
)
from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.options import next_options
from soteria.guidance.tracker import FrontierTracker, TrackingCoverage
from soteria.language.compilation import compile_plan
from soteria.language.values import value_key
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import Alignment, CallEvent, CallRequest, OutcomeStatus, ToolOutcome

INTS = SequenceType(Primitive.INT)
READ = ToolDefinition(
    "oracle.read",
    RecordType((("item", Primitive.INT), ("index", Primitive.INT))),
    Primitive.INT,
    effects=Effects((), ()),
)
SPEC = DecisionSpec("oracle.keep", RecordType((("observed", Primitive.INT),)), Primitive.BOOL)
LEAF = PlanDefinition(
    "oracle.leaf",
    "read",
    (
        State(
            "read",
            (
                Transition(
                    "read",
                    "decision",
                    action=Call(
                        READ.id,
                        (Binding("item", Variable("item")), Binding("index", Variable("index"))),
                        "observed",
                    ),
                ),
            ),
        ),
        State(
            "decision",
            (
                Transition(
                    "decide",
                    "route",
                    action=Decide(SPEC, (Binding("observed", Variable("observed")),), "keep"),
                ),
            ),
        ),
        State("route", (Transition("keep", "done", Variable("keep")), Transition("halt", "halt"))),
        State("done", terminal=Terminal.ACCEPT, output=Variable("observed")),
        State("halt", terminal=Terminal.HALT),
    ),
    parameters=READ.parameters,
    variables=RecordType((("observed", Primitive.INT), ("keep", Primitive.BOOL))),
    result=Primitive.INT,
)
BATCH = PlanDefinition(
    "oracle.batch",
    "iterate",
    (
        State(
            "iterate",
            (
                Transition(
                    "loop",
                    "done",
                    action=ForEach(
                        LEAF.id,
                        Variable("items"),
                        (Binding("item", Variable("item")), Binding("index", Variable("index"))),
                        bind="answers",
                        max_items=2,
                    ),
                ),
            ),
        ),
        State("done", terminal=Terminal.ACCEPT, output=Variable("answers")),
    ),
    parameters=RecordType((("items", INTS),)),
    variables=RecordType((("answers", INTS),)),
    result=INTS,
)
TOOLS = {READ.id: READ}
LIBRARY = {item.id: item for item in (LEAF, BATCH)}
DOMAINS = {READ.id: (0, 1), SPEC.id: (False, True)}


def root(mode, repeat):
    routes = tuple(
        Transition(
            name,
            "again" if repeat else "done",
            action=Invoke(BATCH.id, (Binding("items", Variable("items")),), "answers"),
        )
        for name in ("left", "right")
    )
    states = (State("start", routes, mode),)
    if repeat:
        states += (
            State(
                "again",
                (
                    Transition(
                        "again",
                        "done",
                        action=Invoke(BATCH.id, (Binding("items", Variable("items")),), "answers"),
                    ),
                ),
            ),
        )
    return PlanDefinition(
        "oracle.root",
        "start",
        states + (State("done", terminal=Terminal.ACCEPT, output=Variable("answers")),),
        parameters=BATCH.parameters,
        variables=BATCH.variables,
        result=INTS,
    )


def actual(compiled, tracker):
    positions = set()
    for config in tracker.state.configurations:
        origin = compiled.origin(config.state)
        assert not origin.boundary
        scopes = []
        for scope in compiled.scopes:
            values = {
                name: config.bindings[local]
                for name, local in scope.variables
                if local in config.bindings
            }
            if values:
                from soteria.language.values import freeze

                scopes.append((scope.invocation, scope.plan, value_key(freeze(values))))
        positions.add((origin.plan, origin.source_state, origin.invocation, tuple(sorted(scopes))))
    actions = {
        (
            "tool" if option.decision is None else "decision",
            option.tool if option.decision is None else option.decision.id,
            value_key(option.arguments),
        )
        for option in next_options(tracker.machine, tracker.state.configurations).actions
    }
    witnesses = {
        (
            value_key(item.output),
            tuple(
                ("tool", step.call_id) if step.call_id else ("decision", step.decision_id)
                for step in item.configuration.path
                if step.call_id or step.decision_id
            ),
        )
        for item in tracker.acceptances()
    }
    return positions, actions, witnesses


def check_traces(plan, bindings):
    paths = enumerate_source(plan, bindings, LIBRARY, TOOLS, DOMAINS)
    compiled = compile_plan(plan, TOOLS, LIBRARY)
    traces = {
        tuple((step.kind, step.identifier, step.arguments, step.result) for step in path.steps)
        for path in paths
    }
    compared = 0
    for trace in traces:
        tracker = FrontierTracker(
            PlanMachine(compiled.plan, TOOLS, argument_snapshots=compiled.argument_snapshots),
            bindings,
        )
        accepted = []
        assert actual(compiled, tracker) == expected(replay(paths, accepted))
        for ordinal, (kind, identifier, arguments, result) in enumerate(trace):
            if kind == "tool":
                # Failed, explicitly off-plan and mismatched calls never satisfy an occurrence.
                for suffix, args, alignment, status in (
                    ("failed", arguments, Alignment.AUTO, OutcomeStatus.FAILED),
                    ("off", arguments, Alignment.OFF_PLAN, OutcomeStatus.SUCCESS),
                    ("wrong", {"item": 99, "index": 99}, Alignment.AUTO, OutcomeStatus.SUCCESS),
                    ("real", arguments, Alignment.AUTO, OutcomeStatus.SUCCESS),
                ):
                    request = CallRequest(f"call-{ordinal}-{suffix}", identifier, args, alignment)
                    event = CallEvent(
                        len(tracker.history) + 1, request, ToolOutcome(status, result)
                    )
                    ticket = tracker.prepare(request)
                    tracker.commit(ticket, event)
                    accepted.append(event)
                    assert tracker.commit(ticket, event) == tracker.state
                    assert tracker.state.coverage == TrackingCoverage.EXACT
                    assert actual(compiled, tracker) == expected(replay(paths, accepted))
                    compared += 1
            else:
                wrong = DecisionBinding(f"bad-{ordinal}", identifier, {"observed": 99}, result)
                assert replay(paths, [*accepted, wrong]) is None
                prior = tracker.state
                with pytest.raises(TrackingError):
                    tracker.record_decision(wrong)
                assert tracker.state == prior
                binding = DecisionBinding(f"decision-{ordinal}", identifier, arguments, result)
                tracker.record_decision(binding)
                accepted.append(binding)
                assert tracker.record_decision(binding) == tracker.state
                assert actual(compiled, tracker) == expected(replay(paths, accepted))
                compared += 1
    return compared


@pytest.mark.parametrize("mode", tuple(ChoiceMode))
@pytest.mark.parametrize("items", [(), (7,), (7, 7), (8, 7)])
@pytest.mark.parametrize("repeat", [False, True])
def test_scoped_calls_iterations_decisions_and_halts_match_source_oracle(mode, items, repeat):
    plan = root(mode, repeat)
    count = check_traces(plan, {"items": items})
    assert count > 0 or not items
    # Alternative ordering must have its declared semantics under the independent oracle.
    if mode == ChoiceMode.NONDETERMINISTIC and len(items) == 1:
        reordered = replace(
            plan,
            states=(
                replace(plan.states[0], transitions=tuple(reversed(plan.states[0].transitions))),
                *plan.states[1:],
            ),
        )
        assert check_traces(reordered, {"items": items}) == count


def test_nested_iteration_uses_each_collection_occurrence_and_scoped_return():
    nested = replace(
        BATCH,
        id="oracle.nested",
        parameters=RecordType((("items", SequenceType(INTS)),)),
        variables=RecordType((("answers", SequenceType(INTS)),)),
        result=SequenceType(INTS),
        states=(
            State(
                "iterate",
                (
                    Transition(
                        "outer",
                        "done",
                        action=ForEach(
                            BATCH.id,
                            Variable("items"),
                            (Binding("items", Variable("item")),),
                            bind="answers",
                            max_items=2,
                        ),
                    ),
                ),
            ),
            BATCH.states[1],
        ),
    )
    assert check_traces(nested, {"items": ((7, 7), ())}) > 0
