from dataclasses import replace

import pytest
from test_iteration_validation import BODY, batch
from test_subplan_compilation import ROOT

from soteria.language.plan_encoding import plan_data, plan_from_data
from soteria.language.plans import ChoiceMode, State, Terminal
from soteria.language.values import dumps, freeze, loads, thaw
from soteria.runtime.events import (
    Alignment,
    CallEvent,
    CallRequest,
    OutcomeStatus,
    ToolOutcome,
    event_data,
    event_from_data,
)


@pytest.mark.parametrize(
    "plan",
    [
        ROOT,
        BODY,
        batch(),
        replace(
            ROOT, states=tuple(replace(s, mode=ChoiceMode.NONDETERMINISTIC) for s in ROOT.states)
        ),
        replace(
            ROOT,
            entry="error",
            states=(State("error", terminal=Terminal.ERROR, failure="contract failed"),),
        ),
    ],
)
def test_plan_round_trip_preserves_canonical_identity_and_all_language_constructs(plan):
    encoded = plan_data(plan)
    decoded = plan_from_data(loads(dumps(encoded)))
    assert plan_data(decoded) == encoded
    assert decoded.contract == plan.contract


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.update(extra=True),
        lambda data: data.update(language_version="obsolete"),
        lambda data: data.update(states={}),
        lambda data: data["states"][0].update(mode="random"),
        lambda data: data["states"][0].update(terminal="finished"),
        lambda data: data["states"][0].update(
            output={"kind": "python", "source": "__import__('os')"}
        ),
    ],
)
def test_malformed_or_unsupported_plan_data_is_rejected(mutate):
    data = thaw(plan_data(batch()))
    mutate(data)
    with pytest.raises((TypeError, ValueError)):
        plan_from_data(freeze(data))


@pytest.mark.parametrize(
    "mutation", [{"kind": "execute"}, {"max_items": True}, {"extra": 0}, {"arguments": {}}]
)
def test_nested_action_fields_are_checked_before_construction(mutation):
    data = thaw(plan_data(batch()))
    next(s for s in data["states"] if s["id"] == "start")["transitions"][0]["action"].update(
        mutation
    )
    with pytest.raises((TypeError, ValueError)):
        plan_from_data(freeze(data))


@pytest.mark.parametrize("status", list(OutcomeStatus))
@pytest.mark.parametrize("alignment", list(Alignment))
def test_event_roundtrip_preserves_outcome_and_alignment_intent(status, alignment):
    event = CallEvent(
        3,
        CallRequest("call-3", "app.tool", {"x": True}, alignment),
        ToolOutcome(status, {"nested": (1, None)}, "detail"),
    )
    assert event_from_data(loads(dumps(event_data(event)))) == event
    data = thaw(event_data(event))
    data["request"]["alignment"] = "guess"
    with pytest.raises(ValueError):
        event_from_data(freeze(data))
