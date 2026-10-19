import pytest

from examples.contact_workflow import LOOKUP, TASK, delivery_plan, make_engine
from soteria.guidance.machine import TrackingError
from soteria.guidance.rendering import TokenBudget, apply_guidance
from soteria.language.values import freeze
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome


def session(message="Hello"):
    engine, sent = make_engine()
    inputs = {"recipient": "Ada", "message": message}
    run = engine.start_session(TASK.id, inputs)
    run.install_unverified_plan(delivery_plan(), inputs)
    return engine, run, sent


def test_agent_can_select_references_and_complete_without_repeating_arguments():
    engine, run, sent = session()
    first = run.guidance()
    view = apply_guidance(None, first)
    request = run.action_request(view["actions"][0]["id"], "lookup", first.cursor)
    assert request.arguments == freeze({"name": "Ada"})
    engine.execute(run, request)
    second = run.guidance(cursor=first.cursor)
    view = apply_guidance(view, second, first.cursor)
    assert len(view["actions"]) == 2
    engine.execute(run, run.action_request(view["actions"][0]["id"], "send", second.cursor))
    assert run.before_finish().allowed and len(sent) == 1


def test_pending_calls_and_changed_frontiers_invalidate_prior_references():
    _, run, _ = session()
    first = run.guidance()
    action = apply_guidance(None, first)["actions"][0]["id"]
    ticket = run.before_call(run.action_request(action, "lookup", first.cursor)).ticket
    with pytest.raises(TrackingError, match="current guidance"):
        run.action_request(action, "duplicate", first.cursor)
    pending = apply_guidance(None, run.guidance())
    assert pending["pending"] and not pending["actions"]
    run.after_call(
        ticket, ToolOutcome(OutcomeStatus.SUCCESS, {"email": "ada@example.test", "phone": ""})
    )
    with pytest.raises(TrackingError):
        run.retrieve(action, cursor=first.cursor)


def test_large_arguments_remain_complete_in_requests_and_can_be_retrieved_by_field():
    engine, run, _ = session("x" * 10000)
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"name": "Ada"}))
    guidance = run.guidance(TokenBudget(1200, len))
    view = apply_guidance(None, guidance)
    assert view["needs_expansion"] and guidance.tokens <= 1200
    action = view["actions"][0]
    result = run.retrieve(action["arguments_ref"], cursor=guidance.cursor, path=("address",))
    assert result.data["value"] == "ada@example.test"
    request = run.action_request(action["id"], "send", guidance.cursor)
    assert len(request.arguments["message"]) == 10000
    assert run.history[0].request.arguments == freeze({"name": "Ada"})


def test_event_references_remain_valid_when_guidance_changes():
    engine, run, _ = session()
    engine.execute(run, CallRequest("lookup", LOOKUP.id, {"name": "Ada"}))
    run.install_unverified_plan(delivery_plan(), {"recipient": "Ada", "message": "Hello"})
    result = run.retrieve("event:lookup", path=("outcome", "result", "phone"))
    assert result.data["value"] == "+15550001"
    assert run.history[0].outcome.result["email"] == "ada@example.test"
    assert run.task_type == TASK.id
    assert run.retrieve("task", path=("recipient",)).data["value"] == "Ada"


def test_repeated_unchanged_guidance_uses_a_small_delta_without_advancing_history():
    _, run, _ = session()
    first = run.guidance()
    second = run.guidance(cursor=first.cursor)
    assert second.data["kind"] == "delta" and not second.data["set"]
    assert second.tokens < first.tokens
    assert run.history == ()


def test_references_from_another_session_cannot_authorize_an_action_selection():
    _, first, _ = session()
    _, second, _ = session()
    guidance = first.guidance()
    action = apply_guidance(None, guidance)["actions"][0]["id"]
    second.guidance()
    with pytest.raises(TrackingError, match="current guidance"):
        second.action_request(action, "wrong_session", guidance.cursor)
