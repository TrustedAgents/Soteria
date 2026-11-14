import pytest
from test_review_guidance import READ, SEND, TOOLS, WRITE, commit, routing_plan
from test_session_guidance import session as contact_session

from soteria.guidance.machine import PlanMachine, TrackingError
from soteria.guidance.rendering import TokenBudget, apply_guidance
from soteria.guidance.residual import residual_graph
from soteria.guidance.tracker import FrontierTracker
from soteria.language.plans import ChoiceMode
from soteria.runtime.events import CallRequest
from soteria.runtime.replay import replay_session


def test_residual_contains_future_shared_steps_but_only_current_action_has_an_id():
    engine, run, _ = contact_session()
    before = run.checkpoint()
    guidance = run.guidance(10000)
    view = apply_guidance(None, guidance)
    graph = view["residual"]
    assert len(graph["roots"]) == 1
    assert len(view["actions"]) == 1
    calls = [
        edge["action"]
        for node in graph["nodes"].values()
        for edge in node["transitions"]
        if edge["action"]
    ]
    assert {action["identifier"] for action in calls} == {
        "contact.lookup",
        "contact.email",
        "contact.sms",
    }
    assert all("id" not in action for action in calls)
    assert sum(node["terminal"] == "accept" for node in graph["nodes"].values()) == 1
    assert view["remaining"]["acceptance_required"]
    assert view["remaining"]["completion_obligations"]
    assert run.checkpoint() == before
    assert run.retrieve("residual", cursor=guidance.cursor, budget=10000).data["value"] == graph
    engine.execute(run, CallRequest("lookup", "contact.lookup", {"name": "Ada"}))
    with pytest.raises(TrackingError, match="current guidance"):
        run.retrieve("residual", cursor=guidance.cursor)
    next_view = apply_guidance(None, run.guidance(10000))
    assert (
        next_view["remaining"]["completion_obligations"]
        == view["remaining"]["completion_obligations"]
    )
    assert not any(
        edge["action"] and edge["action"]["identifier"] == "contact.lookup"
        for node in next_view["residual"]["nodes"].values()
        for edge in node["transitions"]
    )


def test_unknown_and_deferred_roots_remain_unresolved_in_residual_graph():
    tracker = FrontierTracker(PlanMachine(routing_plan(mode=ChoiceMode.ORDERED), TOOLS), {})
    commit(tracker, READ.id, True)
    commit(tracker, WRITE.id)
    before = tracker.state
    graph = residual_graph(tracker)
    assert any(
        edge["status"] == "unknown" for root in graph["roots"] for edge in root["transitions"]
    )
    assert tracker.state == before
    commit(tracker, SEND.id, arguments={"flag": True})
    graph = residual_graph(tracker)
    assert graph["roots"] and all(root["status"] == "unresolved_history" for root in graph["roots"])
    assert all(root["pending_events"] == 1 for root in graph["roots"])


def test_iteration_scopes_distinguish_equal_occurrences_and_replay_residual():
    from test_iteration_compilation import TOOL
    from test_iteration_sessions import engine
    from test_iteration_validation import batch

    instance = engine()
    run = instance.start_session("batch.task")
    run.install_unverified_plan(batch(max_items=2), {"values": (7, 7)})
    first = apply_guidance(None, run.guidance(20000))
    scopes = first["residual"]["scopes"]
    invocations = {scope["invocation"] for scope in scopes if scope["invocation"]}
    assert len(invocations) == 2
    assert all(scope["nodes"] for scope in scopes)
    instance.execute(run, CallRequest("first", TOOL.id, {"value": 7}))
    restored = replay_session(run.snapshot, run.checkpoint(), task_type="batch.task")
    actual = run.retrieve("residual", cursor=run.guidance().cursor, budget=20000).data["value"]
    replayed = restored.retrieve("residual", cursor=restored.guidance().cursor, budget=20000).data[
        "value"
    ]
    assert replayed == actual
    assert len({scope["invocation"] for scope in actual["scopes"] if scope["invocation"]}) == 1


def test_exact_small_budget_exposes_residual_expansion_reference():
    _, run, _ = contact_session()
    guidance = run.guidance(TokenBudget(1400, len))
    assert guidance.tokens <= 1400
    view = apply_guidance(None, guidance)
    assert view["needs_expansion"]
    assert view.get("residual_ref") == "residual" or view["details_ref"] == "snapshot"
    summary = run.retrieve("residual", cursor=guidance.cursor, budget=TokenBudget(200, len))
    assert summary.tokens <= 200 and summary.data["needs_expansion"]
    nodes = run.retrieve(
        "residual", cursor=guidance.cursor, path=("nodes",), offset=0, limit=1, budget=10000
    )
    assert len(nodes.data["value"]) == 1 and nodes.data["next_offset"] == 1
