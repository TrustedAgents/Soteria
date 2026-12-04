"""Calls align only with a step that can come next; guidance offers only usable evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from soteria import Effects, Soteria, TaskType, ToolDefinition
from soteria.authoring import (
    Binding,
    Call,
    ChoiceMode,
    Operation,
    Operator,
    PlanDefinition,
    Primitive,
    RecordType,
    State,
    Terminal,
    Transition,
    Variable,
    literal,
)
from soteria.guidance.machine import PlanMachine
from soteria.guidance.rendering import apply_guidance
from soteria.guidance.tracker import FrontierTracker
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome

READ = ToolDefinition("review.read", RecordType(), Primitive.BOOL, effects=Effects(("r",), ()))
WRITE = ToolDefinition("review.write", RecordType(), Primitive.UNIT, effects=Effects((), ("r",)))
SEND = ToolDefinition(
    "review.send", RecordType((("flag", Primitive.BOOL),)), Primitive.UNIT, effects=Effects((), ())
)
AUDIT = ToolDefinition("review.audit", RecordType(), Primitive.UNIT, effects=Effects((), ()))
TOOLS = {tool.id: tool for tool in (READ, WRITE, SEND, AUDIT)}


def commit(tracker, tool, result=None, arguments=None):
    request = CallRequest(f"call{len(tracker.history)}", tool, arguments or {})
    event = CallEvent(len(tracker.history) + 1, request, ToolOutcome(OutcomeStatus.SUCCESS, result))
    return tracker.commit(tracker.prepare(request), event)


def routing_plan(*, updates=False, mode=ChoiceMode.NONDETERMINISTIC):
    route = Transition(
        "route",
        "middle",
        guard=literal(True) if updates else Variable("x"),
        updates=(Binding("y", Variable("x")),) if updates else (),
    )
    return PlanDefinition(
        "review.routing",
        "read",
        (
            State("read", (Transition("read", "write", action=Call(READ.id, bind="x")),)),
            State("write", (Transition("write", "route", action=Call(WRITE.id)),)),
            State("route", (route, Transition("ready", "send")), mode),
            State("middle", (Transition("middle", "send"),)),
            State(
                "send",
                (
                    Transition(
                        "send", "after", action=Call(SEND.id, (Binding("flag", literal(True)),))
                    ),
                ),
            ),
            State("after", (Transition("audit", "done", action=Call(AUDIT.id)),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.BOOL), ("y", Primitive.BOOL))),
    )


@pytest.mark.parametrize("updates", (False, True))
def test_unrelated_call_does_not_suspend_frontier_behind_unknown_pure_routes(updates):
    tracker = FrontierTracker(PlanMachine(routing_plan(updates=updates), TOOLS), {})
    commit(tracker, READ.id, True)
    commit(tracker, WRITE.id)
    before = tracker.state.configurations
    assert {config.state for config in before} == {"route", "send"}
    # audit exists later, but cannot be the *next* action on either route.
    assert not tracker.prepare(CallRequest("audit", AUDIT.id, {})).matches.unresolved
    commit(tracker, AUDIT.id)
    assert tracker.state.configurations == before
    assert not tracker.state.deferred
    commit(tracker, SEND.id, arguments={"flag": True})
    commit(tracker, AUDIT.id)
    assert tracker.acceptances()


def test_actual_possible_next_action_is_still_conservatively_deferred():
    plan = routing_plan(mode=ChoiceMode.ORDERED)
    tracker = FrontierTracker(PlanMachine(plan, TOOLS), {})
    commit(tracker, READ.id, True)
    commit(tracker, WRITE.id)
    assert tracker.prepare(CallRequest("send", SEND.id, {"flag": True})).matches.unresolved
    commit(tracker, SEND.id, arguments={"flag": True})
    assert tracker.state.deferred and not tracker.state.configurations


def boolean_session(expression, *, derived=False):
    states = (
        State("read", (Transition("read", "write", action=Call(READ.id, bind="x")),)),
        State(
            "write",
            (
                Transition(
                    "write",
                    "send",
                    action=Call(WRITE.id),
                    updates=(Binding("y", expression),) if derived else (),
                ),
            ),
        ),
        State(
            "send",
            (
                Transition(
                    "send",
                    "done",
                    action=Call(
                        SEND.id, (Binding("flag", Variable("y") if derived else expression),)
                    ),
                ),
            ),
        ),
        State("done", terminal=Terminal.ACCEPT),
    )
    plan = PlanDefinition(
        "review.boolean",
        "read",
        states,
        variables=RecordType((("x", Primitive.BOOL), ("y", Primitive.BOOL))),
    )
    catalog = SimpleNamespace(
        namespace="review.tools", version="1", types=(), tools=tuple(TOOLS.values())
    )
    engine = Soteria(tools=(catalog,), task_types=(TaskType("review.task"),))
    session = engine.start_session("review.task", {})
    session.install_unverified_plan(plan, {})
    for identifier, tool, result in (("read", READ.id, True), ("write", WRITE.id, None)):
        ticket = session.before_call(CallRequest(identifier, tool, {})).ticket
        session.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))
    return session


@pytest.mark.parametrize("operator, decisive", ((Operator.OR, True), (Operator.AND, False)))
@pytest.mark.parametrize("reverse", (False, True))
def test_selectable_boolean_action_never_contains_irrelevant_stale_source(
    operator, decisive, reverse
):
    operands = (literal(decisive), Variable("x"))
    expression = Operation(operator, operands[::-1] if reverse else operands)
    session = boolean_session(expression)
    guidance = session.guidance()
    view = apply_guidance(None, guidance)
    assert len(view["actions"]) == 1
    request = session.action_request(view["actions"][0]["id"], "send", guidance.cursor)
    assert not request.derivation.sources
    assert session.before_call(request).allowed


def test_required_stale_boolean_stays_unresolved():
    session = boolean_session(Variable("x"))
    view = apply_guidance(None, session.guidance())
    assert not view["actions"] and view["unresolved"]


def test_nested_boolean_and_empty_quantifier_eliminate_only_unused_sources():
    from soteria.authoring import Quantifier, QuantifierKind
    from soteria.language.types import SequenceType

    expressions = (
        Operation(Operator.NOT, (Operation(Operator.AND, (Variable("x"), literal(False))),)),
        Quantifier(
            QuantifierKind.ALL, "item", literal((), SequenceType(Primitive.INT)), Variable("x")
        ),
    )
    for expression in expressions:
        session = boolean_session(expression)
        guidance = session.guidance()
        view = apply_guidance(None, guidance)
        request = session.action_request(view["actions"][0]["id"], "send", guidance.cursor)
        assert not request.derivation.sources and session.before_call(request).allowed


def test_strict_expression_errors_are_not_hidden_by_boolean_reduction():
    from soteria.language.types import SequenceType

    bad = Operation(Operator.AT, (literal((), SequenceType(Primitive.BOOL)), literal(0)))
    expression = Operation(Operator.OR, (literal(True), bad))
    session = boolean_session(expression)
    view = apply_guidance(None, session.guidance())
    assert not view["actions"] and view["coverage"] == "error"
    assert "bounds" in view["issue"]


def test_bound_value_with_transitively_stale_recipe_is_not_selectable():
    from soteria.language.values import freeze
    from soteria.runtime.provenance import EvidenceExpression, evidence_data

    session = boolean_session(literal(True), derived=True)
    config = session.frontier.configurations[0]
    # Original-argument snapshots and externally restored historical values can
    # remain bound while their derivation refers to stale evidence. Eligibility
    # must check the recipe, not merely the expression's missing variables.
    config = replace(
        config,
        bindings=freeze({"y": True}),
        provenance=freeze({"y": evidence_data(EvidenceExpression.from_result("read"))}),
    )
    session._tracker.state = replace(session.frontier, configurations=(config,))
    view = apply_guidance(None, session.guidance())
    assert not view["actions"]
    assert "refreshed evidence" in view["unresolved"][0]["message"]


def test_structural_index_distinguishes_decisions_from_calls_and_stops_at_decisions():
    from soteria.authoring import Decide, DecisionSpec
    from soteria.guidance.machine import Configuration
    from soteria.language.values import freeze
    from soteria.runtime.decisions import DecisionBinding

    specification = DecisionSpec("review.answer", RecordType(), Primitive.BOOL)
    plan = PlanDefinition(
        "review.decision",
        "route",
        (
            State("route", (Transition("route", "decide", guard=Variable("x")),)),
            State("decide", (Transition("decide", "send", action=Decide(specification)),)),
            State(
                "send",
                (
                    Transition(
                        "send", "done", action=Call(SEND.id, (Binding("flag", literal(True)),))
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=RecordType((("x", Primitive.BOOL),)),
    )
    machine = PlanMachine(plan, TOOLS)
    frontier = (Configuration("route", freeze({})),)
    assert machine.match_decision(
        frontier, DecisionBinding("answer", specification.id, {}, True)
    ).unresolved
    assert not machine.match(frontier, SEND.id, {"flag": True}).unresolved
    assert not machine.match(frontier, AUDIT.id, {}).unresolved
