import os
import shutil
from types import SimpleNamespace

import pytest
from test_decision_tracking import decision
from test_decision_validation import PLAN, SPEC
from test_session import READ

from soteria import Soteria, TaskType
from soteria.guidance.machine import TrackingError
from soteria.guidance.rendering import apply_guidance
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import SessionError
from soteria.verification.dafny.runner import DafnyRunner


def engine(runner=None):
    return Soteria(
        tools=(SimpleNamespace(namespace="sample.tools", version="1", types=(), tools=(READ,)),),
        task_types=(TaskType("app.task"),),
        dafny=runner,
    )


def test_guided_decisions_validate_results_and_expose_full_specification_on_demand():
    instance = engine()
    run = instance.start_session("app.task")
    run.install_unverified_plan(PLAN, {})
    guidance = run.guidance()
    view = apply_guidance(None, guidance)
    action = view["actions"][0]
    assert action["decision"] == SPEC.id and "tool" not in action
    assert action["description"] == SPEC.description and action["result_type"] == "int"
    assert guidance.tokens <= 1024
    fetched = run.retrieve(action["specification_ref"], cursor=guidance.cursor)
    assert fetched.data["value"]["description"] == SPEC.description
    with pytest.raises(TrackingError, match="decision binding"):
        run.action_request(action["id"], "fake-call", guidance.cursor)
    original = run.frontier
    bad = run.decision_binding(action["id"], "choose", 2, guidance.cursor)
    assert not run.record_decision(bad).accepted
    assert run.frontier == original and not run.decision_bindings
    good = run.decision_binding(action["id"], "choose", 7, guidance.cursor)
    feedback = run.record_decision(good)
    assert feedback.accepted and run.before_finish().allowed
    assert run.record_decision(good) is feedback
    assert run.retrieve("binding:choose").data["value"]["binding"]["result"] == 7
    assert not run.history  # A computation never fabricates an external call/result.
    with pytest.raises(SessionError, match="Conflicting"):
        run.record_decision(decision("choose", 8))
    restored = instance.restore_session(run.checkpoint(), task_type="app.task")
    assert restored.before_finish() == run.before_finish()
    assert restored.checkpoint() == run.checkpoint()
    restored.install_unverified_plan(PLAN, {})
    restored.record_decision(good)
    assert not restored.before_finish().allowed
    assert restored.record_decision(decision("new", 8)).accepted


def test_pending_calls_block_decisions_and_tool_outcomes_cannot_supply_decision_values():
    run = engine().start_session("app.task")
    run.install_unverified_plan(PLAN, {})
    ticket = run.before_call(CallRequest("read", READ.id, {})).ticket
    assert not run.record_decision(decision()).accepted
    run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, 7))
    assert not run.before_finish().allowed
    assert not run.record_decision(DecisionBinding("unknown", "app.unknown", {}, 7)).accepted
    assert run.record_decision(decision()).accepted


def test_verified_decision_session_and_replay_share_dafny_contract_semantics():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    instance = engine(DafnyRunner(executable))
    run = instance.start_session("app.task")
    artifact = run.verify(PLAN)
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact)
    assert not run.record_decision(decision(result=1)).accepted
    assert run.record_decision(decision()).accepted
    assert run.proof_applicable and run.before_finish().allowed
    restored = instance.restore_session(run.checkpoint(), task_type="app.task")
    assert restored.proof_applicable and restored.before_finish().allowed
