import os
import shutil

import pytest

from examples.contact_workflow import EMAIL, LOOKUP, SMS, TASK, delivery_plan, make_engine
from soteria.language.expressions import literal
from soteria.language.plans import Binding, Call, PlanDefinition, State, Terminal, Transition
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import ProofStatus
from soteria.verification.service import AdmissionError

INPUTS = {"recipient": "Ada", "message": "Your reservation is confirmed."}
CONTACT = {"email": "ada@example.test", "phone": "+15550001"}


@pytest.fixture(scope="module")
def engine():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    return make_engine(dafny=DafnyRunner(executable))[0]


def verified_session(engine):
    run = engine.start_session(TASK.id, INPUTS)
    artifact = run.verify(delivery_plan(), INPUTS)
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact, INPUTS)
    return run


@pytest.mark.parametrize("channel", ["email", "phone"])
@pytest.mark.parametrize("external", [False, True])
def test_each_alternative_completes_through_either_host_integration(engine, channel, external):
    run = verified_session(engine)

    def call(request, result):
        if external:
            authorization = run.before_call(request)
            assert authorization.allowed
            feedback = run.after_call(
                authorization.ticket, ToolOutcome(OutcomeStatus.SUCCESS, result)
            )
        else:
            feedback = engine.execute(run, request).feedback
        assert feedback is not None and not any(check.blocks for check in feedback.checks)

    call(CallRequest("lookup", LOOKUP.id, {"name": "Ada"}), CONTACT)
    assert {config.state for config in run.frontier.configurations} == {"email", "sms"}
    tool = EMAIL if channel == "email" else SMS
    call(
        CallRequest("send", tool.id, {"address": CONTACT[channel], "message": INPUTS["message"]}),
        None,
    )
    assert len(run.history) == 2
    assert run.before_finish().allowed and run.proof_applicable


def test_omitted_lookup_fails_verification_and_runtime_authorization(engine):
    plan = PlanDefinition(
        "contact.omitted_lookup",
        "send",
        (
            State(
                "send",
                (
                    Transition(
                        "send",
                        "done",
                        action=Call(
                            EMAIL.id,
                            (
                                Binding("address", literal(CONTACT["email"])),
                                Binding("message", literal(INPUTS["message"])),
                            ),
                        ),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
    )
    run = engine.start_session(TASK.id, INPUTS)
    artifact = run.verify(plan)
    assert not artifact.report.proved
    assert any(item.status == ProofStatus.UNKNOWN for item in artifact.report.results)
    with pytest.raises(AdmissionError):
        run.install_plan(artifact)
    run.install_unverified_plan(plan, {})
    result = engine.execute(
        run,
        CallRequest("send", EMAIL.id, {"address": CONTACT["email"], "message": INPUTS["message"]}),
    )
    assert not result.dispatched and run.history == ()


def test_changed_recipient_is_blocked_without_advancing_frontier(engine):
    run = verified_session(engine)
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"name": "Ada"}))
    frontier = run.frontier
    result = engine.execute(
        run,
        CallRequest(
            "wrong", EMAIL.id, {"address": "wrong@example.test", "message": INPUTS["message"]}
        ),
    )
    assert not result.dispatched
    assert run.frontier == frontier and len(run.history) == 1


def test_runtime_checks_detect_a_breached_static_tool_assumption(engine):
    run = verified_session(engine)
    ticket = run.before_call(CallRequest("lookup", LOOKUP.id, {"name": "Ada"})).ticket
    feedback = run.after_call(
        ticket, ToolOutcome(OutcomeStatus.SUCCESS, {"email": "", "phone": ""})
    )
    assert any(check.blocks for check in feedback.checks)
    assert len(run.history) == 1
    assert not run.before_finish().allowed and not run.proof_applicable
