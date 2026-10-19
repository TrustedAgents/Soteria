from dataclasses import replace

import pytest

from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.tracker import FrontierTracker, TrackingCoverage
from soteria.interfaces.tools import Effects, ToolDefinition
from soteria.language.expressions import Variable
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
from soteria.runtime.events import Alignment, CallEvent, CallRequest, OutcomeStatus, ToolOutcome


@pytest.fixture
def tracker():
    lookup = ToolDefinition(
        "sample.lookup", RecordType(), Primitive.INT, effects=Effects(("contacts",), ())
    )
    email = ToolDefinition(
        "sample.email",
        RecordType((("id", Primitive.INT),)),
        Primitive.UNIT,
        effects=Effects((), ()),
    )
    sms = replace(email, id="sample.sms")
    write = ToolDefinition(
        "sample.write", RecordType(), Primitive.UNIT, effects=Effects((), ("contacts",))
    )
    tools = {tool.id: tool for tool in (lookup, email, sms, write)}
    plan = PlanDefinition(
        "sample.notify",
        "start",
        (
            State(
                "start",
                (
                    Transition("lookup_email", "email", action=Call(lookup.id, bind="id")),
                    Transition("lookup_sms", "sms", action=Call(lookup.id, bind="id")),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State(
                "email",
                (
                    Transition(
                        "email", "done", action=Call(email.id, (Binding("id", Variable("id")),))
                    ),
                ),
            ),
            State(
                "sms",
                (Transition("sms", "done", action=Call(sms.id, (Binding("id", Variable("id")),))),),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("id", Primitive.INT),)),
    )
    return FrontierTracker(PlanMachine(plan, tools), {})


def apply(
    tracker, tool, result=None, args=None, alignment=Alignment.AUTO, status=OutcomeStatus.SUCCESS
):
    index = len(tracker.history) + 1
    request = CallRequest(f"call-{index}", tool, args or {}, alignment)
    prepared = tracker.prepare(request)
    event = CallEvent(index, request, ToolOutcome(status, result))
    return prepared, event, tracker.commit(prepared, event)


def test_callback_deduplication_never_advances_again(tracker):
    prepared, event, state = apply(tracker, "sample.lookup", 7)
    assert {config.state for config in state.configurations} == {"email", "sms"}
    assert tracker.commit(prepared, event) == state
    assert len(tracker.history) == 1
    with pytest.raises(TrackingError, match="changed"):
        tracker.commit(prepared, replace(event, outcome=ToolOutcome(OutcomeStatus.SUCCESS, 8)))
    assert len(tracker.history) == 1


def test_matching_action_commits_to_matching_alternatives(tracker):
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.email", args={"id": 7})
    assert len(tracker.acceptances()) == 1
    assert {config.state for config in tracker.state.configurations} == {"done"}
    assert len(tracker.history) == 2


def test_explicit_deviation_does_not_complete_matching_step(tracker):
    apply(tracker, "sample.lookup", 7, alignment=Alignment.OFF_PLAN)
    assert tracker.state.configurations[0].state == "start"
    assert not tracker.acceptances()
    apply(tracker, "sample.lookup", 7)
    assert {config.state for config in tracker.state.configurations} == {"email", "sms"}


@pytest.mark.parametrize("status", (OutcomeStatus.FAILED, OutcomeStatus.UNCERTAIN))
def test_failed_or_uncertain_call_is_recorded_without_progress(tracker, status):
    apply(tracker, "sample.lookup", status=status)
    assert len(tracker.history) == 1
    assert tracker.state.configurations[0].state == "start"
    assert not tracker.acceptances()


def test_write_invalidates_observations_and_preserves_unresolved_alignment(tracker):
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.write")
    assert all("id" not in config.bindings for config in tracker.state.configurations)
    apply(tracker, "sample.email", args={"id": 7})
    assert not tracker.state.configurations
    assert tracker.state.deferred
    assert not tracker.acceptances()
    assert tracker.state.deferred[0].events[0].request.tool == "sample.email"


def test_stale_ticket_does_not_rewrite_history(tracker):
    old = tracker.prepare(CallRequest("old", "sample.lookup", {}))
    apply(tracker, "sample.lookup", 7)
    with pytest.raises(TrackingError, match="prepared"):
        tracker.commit(old, CallEvent(2, old.request, ToolOutcome(OutcomeStatus.SUCCESS, 7)))
    assert len(tracker.history) == 1


def test_tracking_limit_keeps_actual_event_and_prevents_false_acceptance(tracker):
    tracker.machine.limit = 1
    apply(tracker, "sample.lookup", 7)
    assert tracker.state.coverage == TrackingCoverage.INCOMPLETE
    assert len(tracker.history) == 1
    assert not tracker.acceptances()


def test_bad_result_keeps_actual_event_and_reports_error(tracker):
    apply(tracker, "sample.lookup", True)
    assert tracker.state.coverage == TrackingCoverage.ERROR
    assert len(tracker.history) == 1
    assert not tracker.acceptances()


def test_plan_replacement_can_pin_prior_history_without_marking_steps_done(tracker):
    apply(tracker, "sample.lookup", 7)
    replacement = FrontierTracker(tracker.machine, {}, history=tracker.history)
    assert replacement.state.configurations[0].state == "start"
    assert len(replacement.history) == 1
    apply(replacement, "sample.lookup", 8)
    assert len(replacement.history) == 2


def test_bad_accepting_postcondition_is_reported(tracker):
    from soteria.language.expressions import literal
    from soteria.language.plans import PlanContract

    plan = replace(tracker.machine.plan, contract=PlanContract(ensures=literal(False)))
    tracker = FrontierTracker(PlanMachine(plan, tracker.machine.tools), {})
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.email", args={"id": 7})
    completion = tracker.completion()
    assert not completion.witnesses
    assert "postcondition" in completion.issues[0]


def test_unexpected_tracking_failure_cannot_lose_the_event_or_claim_success(tracker, monkeypatch):
    def broken_close(configurations):
        raise RuntimeError("Interpreter failure")

    monkeypatch.setattr(tracker.machine, "close", broken_close)
    apply(tracker, "sample.lookup", 7)
    assert len(tracker.history) == 1
    assert tracker.state.coverage == TrackingCoverage.ERROR
    assert "Interpreter failure" in tracker.state.issue
    assert not tracker.acceptances()


def test_resource_limit_includes_deferred_alignments(tracker):
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.write")
    tracker.machine.limit = 1
    apply(tracker, "sample.email", args={"id": 7})
    assert tracker.state.coverage == TrackingCoverage.INCOMPLETE
    assert len(tracker.history) == 3
