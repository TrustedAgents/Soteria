from dataclasses import replace

from test_session_guidance import session

from examples.contact_workflow import LOOKUP, TASK
from soteria import CallRequest, EvidenceExpression, ResultReference
from soteria.authoring import Field, Record, Variable, literal
from soteria.guidance.rendering import apply_guidance
from soteria.runtime.replay import replay_session


def test_action_reference_materializes_derivation_without_model_resending_results():
    engine, run, sent = session()
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"name": "Ada"}))
    guidance = run.guidance()
    action = apply_guidance(None, guidance)["actions"][0]
    request = run.action_request(action["id"], "send", guidance.cursor)
    assert request.derivation.sources[0][1].call_id == "lookup"
    assert engine.execute(run, request).dispatched
    assert len(sent) == 1 and run.before_finish().allowed
    restored = replay_session(run.snapshot, run.checkpoint(), task_type=TASK.id)
    assert restored.history == run.history
    assert restored.frontier == run.frontier


def test_attaching_a_real_source_cannot_certify_different_arguments():
    engine, run, sent = session()
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"name": "Ada"}))
    guidance = run.guidance()
    action = apply_guidance(None, guidance)["actions"][0]
    request = run.action_request(action["id"], "send", guidance.cursor)
    bad = replace(request, arguments={**request.arguments, "address": "unrelated@example.test"})
    result = engine.execute(run, bad)
    assert not result.dispatched and not sent
    assert result.authorization.checks[0].id == "call.derivation"
    assert len(run.history) == 1
    assert engine.execute(run, request).dispatched


def test_external_host_can_construct_checked_arguments_from_specific_fields():
    engine, run, _ = session()
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"name": "Ada"}))
    guidance = run.guidance()
    action = next(
        item for item in apply_guidance(None, guidance)["actions"] if "email" in item["tool"]
    )
    recipe = EvidenceExpression(
        Record((("address", Field(Variable("contact"), "email")), ("message", literal("Hello")))),
        (("contact", ResultReference("lookup")),),
    )
    request = run.derive_call("send", action["tool"], recipe)
    assert request.arguments["address"] == "ada@example.test"
    ticket = run.before_call(request).ticket
    assert ticket.request.derivation == recipe
    # Host dispatches ticket.request, preserving exactly the materialized arguments.
    assert ticket.request.arguments == request.arguments
