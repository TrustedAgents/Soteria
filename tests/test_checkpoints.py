import pytest
from test_session import PLAN, READ, WRITE, session

from soteria.language.values import thaw
from soteria.runtime.checkpoints import SessionCheckpoint
from soteria.runtime.events import Alignment, CallRequest, OutcomeStatus, ToolOutcome


def test_checkpoint_roundtrip_preserves_pending_identity_and_is_detached_from_host_data():
    run = session()
    ticket = run.before_call(CallRequest("read", READ.id, {}, Alignment.OFF_PLAN)).ticket
    saved = run.checkpoint()
    assert SessionCheckpoint.from_json(saved.to_json()) == saved
    assert saved.data["state"]["pending"]["id"] == ticket.id
    assert saved.data["state"]["pending"]["request"]["alignment"] == "off_plan"
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 7))
    assert not saved.data["state"]["history"]
    assert [item["kind"] for item in run.checkpoint().data["journal"]] == [
        "install",
        "authorize",
        "outcome",
    ]
    copy = thaw(saved.data)
    restored = SessionCheckpoint(copy)
    copy["journal"].clear()
    assert restored == saved


def test_duplicate_callbacks_and_denials_do_not_create_extra_journal_events():
    run = session()
    ticket = run.before_call(CallRequest("write", WRITE.id, {})).ticket
    outcome = ToolOutcome(OutcomeStatus.UNCERTAIN, message="No response")
    run.after_call(ticket, outcome)
    saved = run.checkpoint()
    assert not run.before_call(CallRequest("retry", WRITE.id, {})).allowed
    run.after_call(ticket, outcome)
    assert run.checkpoint() == saved
    run.install_unverified_plan(PLAN, {})
    assert run.checkpoint().data["state"]["uncertain"] == saved.data["state"]["uncertain"]
    assert len(run.checkpoint().data["journal"]) == 4


@pytest.mark.parametrize(
    "mutation",
    [
        {"format": "old"},
        {"language": "0"},
        {"compiler": "0"},
        {"frontier_limit": True},
        {"journal": {}},
        {"extra": 0},
    ],
)
def test_incompatible_checkpoint_envelopes_are_rejected(mutation):
    data = thaw(session().checkpoint().data)
    data.update(mutation)
    with pytest.raises((TypeError, ValueError)):
        SessionCheckpoint(data)
