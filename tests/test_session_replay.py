from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_hierarchical_sessions import ROOT, TOOL, engine
from test_session import PLAN, READ, TASK, WRITE, session
from test_tracker import tracker as tracker
from test_verified_admission import StubRunner

from soteria import load_configuration
from soteria.guidance.machine import TrackingError
from soteria.language.values import thaw
from soteria.runtime.checkpoints import SessionCheckpoint
from soteria.runtime.events import Alignment, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.replay import replay_session
from soteria.runtime.session import Session, SessionError
from soteria.verification.reports import ProofStatus
from soteria.verification.service import AdmissionError


def replay(run):
    saved = SessionCheckpoint.from_json(run.checkpoint().to_json())
    return replay_session(run.snapshot, saved, task_type=run.task_type)


def test_pending_ticket_is_preserved_without_dispatch_and_accepts_the_original_callback():
    run = session()
    old = run.guidance()
    ticket = run.before_call(CallRequest("read", READ.id, {})).ticket
    restored = replay(run)
    assert restored.checkpoint() == run.checkpoint()
    assert not restored.before_call(CallRequest("retry", READ.id, {})).allowed
    restored.guidance()
    with pytest.raises(TrackingError, match="current guidance"):
        restored.action_request("a0", "stale", old.cursor)
    outcome = ToolOutcome(OutcomeStatus.SUCCESS, 7)
    feedback = restored.after_call(ticket, outcome)
    assert restored.after_call(ticket, outcome) is feedback
    completed = replay(restored)
    assert completed.after_call(ticket, outcome).event == feedback.event
    assert completed.before_finish().allowed
    with pytest.raises(SessionError, match="Conflicting"):
        completed.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 8))


def test_hierarchy_and_replacement_replay_preserve_actual_history_and_new_frontier():
    instance = engine()
    run = instance.start_session("app.task")
    run.install_unverified_plan(ROOT, {})
    instance.execute(run, CallRequest("one", TOOL.id, {}))
    restored = instance.restore_session(run.checkpoint(), task_type="app.task")
    assert restored.frontier == run.frontier
    restored.install_unverified_plan(ROOT, {})
    instance.execute(restored, CallRequest("off", TOOL.id, {}, Alignment.OFF_PLAN))
    instance.execute(restored, CallRequest("two", TOOL.id, {}))
    replacement = instance.restore_session(restored.checkpoint(), task_type="app.task")
    assert not replacement.before_finish().allowed and len(replacement.history) == 3
    instance.execute(replacement, CallRequest("three", TOOL.id, {}))
    assert replacement.before_finish().allowed
    assert len(replacement.history) == 4


def test_uncertain_effects_and_invalid_results_survive_replay_and_replanning():
    run = session()
    ticket = run.before_call(CallRequest("write", WRITE.id, {})).ticket
    run.after_call(ticket, ToolOutcome(OutcomeStatus.UNCERTAIN))
    restored = replay(run)
    restored.install_unverified_plan(PLAN, {})
    assert not replay(restored).before_call(CallRequest("retry", WRITE.id, {})).allowed
    other = session()
    ticket = other.before_call(CallRequest("read", READ.id, {})).ticket
    other.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, True))
    other.install_unverified_plan(PLAN, {})
    restored = replay(other)
    assert restored.breaches == other.breaches and restored.breaches
    assert not restored.before_finish().allowed


def test_incompatible_configuration_task_and_limits_are_rejected():
    run = session()
    saved = run.checkpoint()
    with pytest.raises(SessionError, match="configuration or task"):
        replay_session(run.snapshot, saved, task_type="sample.other")
    with pytest.raises(SessionError, match="configuration or task"):
        replay_session(
            replace(run.snapshot, tools=(replace(READ, description="changed"), WRITE)),
            saved,
            task_type=TASK.id,
        )
    with pytest.raises(SessionError, match="resource limit"):
        replay_session(run.snapshot, saved, task_type=TASK.id, frontier_limit=1)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda data: data["state"].update(proof_applicable=True),
        lambda data: data["state"]["frontier"].update(coverage="exact", configurations=[]),
        lambda data: data["journal"][-1]["ticket"].update(index=100),
        lambda data: data["journal"][-1]["ticket"].update(session="foreign"),
        lambda data: data["journal"][-1].update(kind="execute"),
    ],
)
def test_saved_state_claims_cannot_override_replayed_semantics(mutation):
    run = session()
    run.before_call(CallRequest("read", READ.id, {}))
    data = thaw(run.checkpoint().data)
    mutation(data)
    with pytest.raises((SessionError, ValueError)):
        replay_session(run.snapshot, SessionCheckpoint(data), task_type=TASK.id)


def test_multiple_frontiers_and_deferred_histories_survive_replay(request):
    source = request.getfixturevalue("tracker")
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(
                namespace="sample.tools",
                version="1",
                types=(),
                tools=tuple(source.machine.tools.values()),
            ),
        ),
        task_types=(TASK,),
    )
    run = Session(snapshot, TASK.id)
    run.install_unverified_plan(source.machine.plan, {})
    for index, tool, args, result in (
        (1, "sample.lookup", {}, 7),
        (2, "sample.write", {}, None),
        (3, "sample.email", {"id": 7}, None),
    ):
        ticket = run.before_call(CallRequest(str(index), tool, args)).ticket
        run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))
        restored = replay(run)
        assert restored.frontier == run.frontier
        assert restored.checkpoint() == run.checkpoint()
        if index == 1:
            assert len(restored.frontier.configurations) == 2
    assert restored.frontier.deferred and not restored.before_finish().allowed


def test_verified_replay_rechecks_admission_and_reuses_only_exact_proof_cache():
    runner = StubRunner()
    instance = engine(runner=runner)
    run = instance.start_session("app.task")
    run.install_plan(run.verify(ROOT))
    instance.execute(run, CallRequest("one", TOOL.id, {}))
    saved = run.checkpoint()
    restored = instance.restore_session(saved, task_type="app.task")
    assert restored.proof_applicable and runner.calls == 1
    assert restored.frontier == run.frontier
    # Compositionally: one child certificate and one parent proof, none on restore.
    modular_runner = StubRunner()
    modular = engine(runner=modular_runner, modular=True)
    proved = modular.start_session("app.task")
    proved.install_plan(proved.verify(ROOT))
    modular.execute(proved, CallRequest("one", TOOL.id, {}))
    again = modular.restore_session(proved.checkpoint(), task_type="app.task")
    assert again.proof_applicable and modular_runner.calls == 2
    unavailable = engine(runner=StubRunner(ProofStatus.UNKNOWN))
    with pytest.raises(AdmissionError, match="every obligation"):
        unavailable.restore_session(saved, task_type="app.task")
