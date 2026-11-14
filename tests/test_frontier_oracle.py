"""Compare the incremental tracker with independently enumerated whole paths.

The oracle does not call the machine's closure, matching, binding, or guard
helpers. It enumerates complete paths first and replays each trace prefix from
scratch, including the global convention for unmatched calls as deviations.
"""

from itertools import product

from soteria.guidance.machine import PlanMachine
from soteria.guidance.tracker import FrontierTracker
from soteria.interfaces.tools import Effects, ToolDefinition
from soteria.language.expressions import Variable, evaluate, literal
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
from soteria.language.values import freeze, value_equal, value_key
from soteria.runtime.events import Alignment, CallEvent, CallRequest, OutcomeStatus, ToolOutcome


def enumerate_paths(plan):
    states = {state.id: state for state in plan.states}

    def walk(name, prefix):
        state = states[name]
        if state.terminal:
            yield prefix, name
        for index, transition in enumerate(state.transitions):
            yield from walk(transition.target, prefix + ((state, index, transition),))

    return tuple(walk(plan.entry, ()))


def replay_paths(plan, events):
    schema = dict(plan.parameters.fields + plan.variables.fields)

    def value(expr, bindings):
        result = evaluate(expr, bindings, schema)
        assert result.known, result
        return result.value

    def enabled(state, index, bindings):
        if state.mode == ChoiceMode.ORDERED:
            for prior in state.transitions[:index]:
                if value(prior.guard, bindings):
                    return False
        return value(state.transitions[index].guard, bindings)

    def apply_updates(transition, bindings):
        result = dict(bindings)
        for update in transition.updates:
            result[update.name] = value(update.value, result)
        return result

    def normalize(paths):
        active = []
        for path, terminal, offset, bindings in paths:
            while offset < len(path):
                state, index, transition = path[offset]
                if not enabled(state, index, bindings):
                    break
                if transition.action is not None:
                    active.append((path, terminal, offset, bindings))
                    break
                bindings = apply_updates(transition, bindings)
                offset += 1
            else:
                active.append((path, terminal, offset, bindings))
        return active

    paths = normalize([(path, terminal, 0, {}) for path, terminal in enumerate_paths(plan)])
    for event in events:
        if (
            event.request.alignment == Alignment.OFF_PLAN
            or event.outcome.status != OutcomeStatus.SUCCESS
        ):
            continue
        successors = []
        for path, terminal, offset, bindings in paths:
            if offset == len(path):
                continue
            transition = path[offset][2]
            call = transition.action
            arguments = freeze({arg.name: value(arg.value, bindings) for arg in call.arguments})
            if call.tool != event.request.tool or not value_equal(
                arguments, event.request.arguments
            ):
                continue
            updated = dict(bindings)
            if call.bind is not None:
                updated[call.bind] = event.outcome.result
            updated = apply_updates(transition, updated)
            successors.append((path, terminal, offset + 1, updated))
        if successors:
            paths = normalize(successors)
    return {
        (terminal if offset == len(path) else path[offset][0].id, value_key(freeze(bindings)))
        for path, terminal, offset, bindings in paths
    }


def generated_plan(mode, reverse, distinct_bindings):
    routes = tuple(
        Transition(
            f"route{i}", "read", updates=(Binding("x", literal(i if distinct_bindings else 0)),)
        )
        for i in range(2)
    )
    if reverse:
        routes = routes[::-1]
    read = Call("sample.read", (Binding("id", Variable("x")),), "result")
    return PlanDefinition(
        "sample.generated",
        "start",
        (
            State("start", routes, mode),
            State("read", (Transition("read", "repeat", action=read),)),
            State("repeat", (Transition("repeat", "done", action=read),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("result")),
        ),
        variables=RecordType((("x", Primitive.INT), ("result", Primitive.INT))),
        result=Primitive.INT,
    )


def test_generated_trace_prefixes_agree_with_independent_path_enumeration():
    tool = ToolDefinition(
        "sample.read", RecordType((("id", Primitive.INT),)), Primitive.INT, effects=Effects((), ())
    )
    alphabet = (
        (0, Alignment.AUTO, OutcomeStatus.SUCCESS),
        (1, Alignment.AUTO, OutcomeStatus.SUCCESS),
        (2, Alignment.AUTO, OutcomeStatus.SUCCESS),
        (0, Alignment.OFF_PLAN, OutcomeStatus.SUCCESS),
        (0, Alignment.AUTO, OutcomeStatus.FAILED),
    )
    prefixes_checked = 0
    for mode, reverse, distinct in product(ChoiceMode, (False, True), (False, True)):
        plan = generated_plan(mode, reverse, distinct)
        machine = PlanMachine(plan, {tool.id: tool})
        for sequence in product(alphabet, repeat=3):
            tracker = FrontierTracker(machine, {})
            events = []
            for index, (argument, alignment, status) in enumerate(sequence, 1):
                request = CallRequest(f"event-{index}", tool.id, {"id": argument}, alignment)
                event = CallEvent(index, request, ToolOutcome(status, 10 + index))
                tracker.commit(tracker.prepare(request), event)
                events.append(event)
                actual = {
                    (config.state, value_key(config.bindings))
                    for config in tracker.state.configurations
                }
                assert actual == replay_paths(plan, events), (
                    mode,
                    reverse,
                    distinct,
                    sequence,
                    index,
                )
                assert not tracker.state.issue
                prefixes_checked += 1
    assert prefixes_checked == 3000


def test_next_observable_index_agrees_with_independent_complete_path_enumeration():
    from test_review_guidance import TOOLS, routing_plan

    # This oracle enumerates full paths and takes each suffix's first observable
    # edge, independently of the machine's pure-continuation dynamic program.
    for mode, updates in product(ChoiceMode, (False, True)):
        plan = routing_plan(mode=mode, updates=updates)
        expected = {state.id: set() for state in plan.states}
        for path, _ in enumerate_paths(plan):
            for offset, (state, _, _) in enumerate(path):
                first = next(
                    (edge.action for _, _, edge in path[offset:] if edge.action is not None), None
                )
                if first is not None:
                    expected[state.id].add((Call, first.tool))
        machine = PlanMachine(plan, TOOLS)
        assert machine.next_observable == {
            name: frozenset(actions) for name, actions in expected.items()
        }
