from dataclasses import replace

import pytest
from test_tracker import apply
from test_tracker import tracker as tracker_fixture

from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.reconciliation import CheckedBinding, historical_target, replay_progress
from soteria.guidance.tracker import FrontierTracker
from soteria.language.expressions import literal
from soteria.language.plans import Binding
from soteria.runtime.historical import HistoricalBinding, configuration_id
from soteria.runtime.provenance import EvidenceExpression


@pytest.fixture
def tracker():
    return tracker_fixture.__wrapped__()


def evidence(config, value=7, id="fact", ordinal=3):
    return CheckedBinding(
        HistoricalBinding(
            id,
            ordinal,
            configuration_id(config),
            "id",
            EvidenceExpression.from_result("historical-receipt"),
        ),
        value,
        ("contacts",),
    )


def test_reconciliation_replays_all_frontiers_under_global_auto_matching(tracker):
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.write")
    email, sms = tracker.state.configurations
    apply(tracker, "sample.email", args={"id": 7})
    assert not tracker.acceptances() and tracker.state.deferred
    checked = (evidence(email), evidence(sms, id="other"))
    replay = replay_progress(tracker, checked)
    assert {config.state for config in replay.state.configurations} == {"done"}
    assert len(replay.acceptances()) == 1
    assert replay.history == tracker.history and not replay.state.deferred
    assert tracker.state.deferred  # Failed or speculative replay never mutates its input.
    assert historical_target(tracker, checked[0].claim).after_call_index == 2


def test_known_match_prunes_newly_established_incompatible_alternative(tracker):
    # The SMS route uses an independent literal; its prior confirmed match must
    # prevent the unknown email route from treating that event as an ignored call.
    plan = tracker.machine.plan
    sms = plan.states[2]
    sms = replace(
        sms,
        transitions=(
            replace(
                sms.transitions[0],
                action=replace(sms.transitions[0].action, arguments=(Binding("id", literal(7)),)),
            ),
        ),
    )
    plan = replace(plan, states=(plan.states[0], plan.states[1], sms, plan.states[3]))
    tracker = FrontierTracker(PlanMachine(plan, tracker.machine.tools), {})
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.write")
    email = next(config for config in tracker.state.configurations if config.state == "email")
    apply(tracker, "sample.sms", args={"id": 7})
    replay = replay_progress(tracker, (evidence(email),))
    assert {config.state for config in replay.state.configurations} == {"done"}
    assert all(config.path[-1].transition == "sms" for config in replay.state.configurations)


def test_later_writes_invalidate_historical_fact_even_before_receipt_arrives(tracker):
    apply(tracker, "sample.lookup", 7)
    apply(tracker, "sample.write")
    email = tracker.state.configurations[0]
    apply(tracker, "sample.email", args={"id": 8})  # Historical value 7 makes this a deviation.
    apply(tracker, "sample.write")
    apply(tracker, "sample.email", args={"id": 7})
    replay = replay_progress(tracker, (evidence(email),))
    assert not replay.acceptances() and replay.state.deferred


def test_wrong_targets_known_values_and_wrong_types_cannot_change_progress(tracker):
    apply(tracker, "sample.lookup", 7)
    config = tracker.state.configurations[0]
    apply(tracker, "sample.email", args={"id": 7})
    for checked in (
        evidence(config, ordinal=2),
        evidence(config, value=True, ordinal=2),
        evidence(config, ordinal=99),
    ):
        before = tracker.state
        with pytest.raises(TrackingError):
            replay_progress(tracker, (checked,))
        assert tracker.state == before
