import json
import os
from pathlib import Path

import pytest

pytest.importorskip("tau2")
from tau2.data_model.message import UserMessage
from tau2.utils import DATA_DIR

from benchmarks.tau2_airline.agent import Agent
from benchmarks.tau2_airline.bridge import make_engine
from benchmarks.tau2_airline.evaluate import audit
from benchmarks.tau2_retail.native import environment
from benchmarks.tau2_retail.normalization import decode_response, error_status
from soteria.runtime.events import OutcomeStatus


def test_native_retail_string_and_structured_results():
    assert decode_response("calculate", "3.0") == "3.0"
    assert decode_response("find_user_id_by_email", "123") == "123"
    assert decode_response("list_all_product_types", '{"shoes":"001"}') == {"shoes": "001"}
    assert decode_response("get_order_details", "Order not found", error=True) == "Order not found"
    assert error_status("get_order_details", "error") == OutcomeStatus.FAILED
    assert error_status("modify_pending_order_items", "error") == OutcomeStatus.UNCERTAIN


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_retail_certified_native_write_and_wire_replay():
    data = Path(DATA_DIR) / "tau2/domains/retail"
    if not (data / "db.json").exists():
        pytest.skip("Native retail data unavailable")
    rows = []

    def save(kind, value):
        rows.append(dict(kind=kind, value=value))

    env = environment(data, save=save)
    env.set_state(None, None, [])
    order = next(order for order in env.tools.db.orders.values() if order.status == "pending")
    user = env.tools.db.users[order.user_id]
    bindings = dict(
        order_id=order.order_id,
        reason="no longer needed",
        email=user.email,
        first_name="",
        last_name="",
        zip="",
    )
    decisions = iter(
        [
            {"plan_id": "retail.cancel_order", "bindings": bindings},
            {"message": "Your order was cancelled."},
        ]
    )

    class Scripted:
        def complete(self, messages, **kwargs):
            assert "retail.cancel_order" in messages[0]["content"]
            assert "airline." not in messages[0]["content"]
            return {"choices": [{"message": {"content": json.dumps(next(decisions))}}]}

    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(domain_name="retail"),
        domain_name="retail",
        transport=Scripted(),
        save=save,
        subplans=True,
    )
    state = agent.get_init_state()
    message = UserMessage(role="user", content="Yes, cancel that order.")
    for _ in range(4):
        message, state = agent.generate_next_message(message, state)
        if message.tool_calls:
            message = env.get_response(message.tool_calls[0])
    assert message.content == "Your order was cancelled."
    assert order.status == "cancelled"
    assert [row["value"]["name"] for row in rows if row["kind"] == "native_call"] == [
        "find_user_id_by_email",
        "get_order_details",
        "cancel_pending_order",
    ]
    writes = [row["value"] for row in rows if row["kind"] == "database_after_write"]
    assert (
        len(writes) == 1
        and writes[0]["database"]["orders"][order.order_id]["status"] == "cancelled"
    )
    score = audit(rows, domain_name="retail")
    assert score["conformance"] is True and score["checked_events"] == 3, score
    permission_rows = [row for row in rows if row["kind"] != "authorization"]
    assert audit(permission_rows, domain_name="retail")["conformance"] is False
    last_reply = next(r for r in reversed(rows) if r["kind"] == "native_reply")
    assert (
        audit([r for r in rows if r is not last_reply], domain_name="retail")["conformance"] is None
    )


def test_reference_replay_continues_after_rejected_lookup():
    from tau2.data_model.tasks import Task

    from benchmarks.tau2_scoring import replay_reference

    data = Path(DATA_DIR) / "tau2/domains/retail"
    if not (data / "db.json").exists():
        pytest.skip("Native retail data unavailable")
    raw = next(t for t in json.loads((data / "tasks.json").read_text()) if t["id"] == "4")
    golden, errors = replay_reference(environment(data), Task.model_validate(raw))
    assert [(e["name"], e["error"]) for e in errors] == [
        ("get_product_details", "Product not found")
    ]
    changed = [
        a["arguments"]["order_id"]
        for a in raw["evaluation_criteria"]["actions"]
        if a["name"] == "modify_pending_order_items"
    ]
    assert changed and all(
        golden["orders"][order_id]["status"] == "pending (item modified)" for order_id in changed
    )


@pytest.mark.parametrize(
    "assertions,grades,expected_reward",
    [([], [], 1), (["State the quantity."], [False], 0), (["State the quantity."], [], None)],
)
def test_native_judge_is_scored_independently_from_actual_database(
    tmp_path, monkeypatch, assertions, grades, expected_reward
):
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.registry import registry

    from benchmarks.tau2_airline.recording import Recorder
    from benchmarks.tau2_scoring import score_task

    data = Path(DATA_DIR) / "tau2/domains/retail"
    if not (data / "db.json").exists():
        pytest.skip("Native retail data unavailable")
    raw = json.loads((data / "tasks.json").read_text())[0]
    raw["evaluation_criteria"] = {
        "actions": [],
        "reward_basis": ["DB", "NL_ASSERTION"],
        "nl_assertions": assertions,
    }
    task = Task.model_validate(raw)
    try:
        registry.get_env_constructor("soteria_retail")
    except KeyError:
        registry.register_domain(
            lambda solo_mode=False: environment(data, solo_mode=solo_mode), "soteria_retail"
        )
    sim = SimulationRun(
        id="test",
        task_id=task.id,
        start_time="",
        end_time="",
        duration=0,
        termination_reason="user_stop",
        messages=[],
    )

    class Judge:
        def complete(self, messages, *, actor, json_mode):
            assert assertions and actor == "native_nl_judge" and json_mode
            assert assertions[0] in messages[-1]["content"]
            response = {
                "results": [
                    {"expectedOutcome": a, "reasoning": "Test grade", "metExpectation": grade}
                    for a, grade in zip(assertions, grades)
                ]
            }
            return {"choices": [{"message": {"content": json.dumps(response)}}]}

        def metrics(self):
            return {"calls": 1}

        def close(self):
            pass

    monkeypatch.setattr("benchmarks.tau2_scoring.make_transport", lambda *a, **kw: Judge())
    env = environment(data)
    Recorder(tmp_path)("initial_database", env.tools.db.model_dump(mode="json"))
    result = score_task(
        tmp_path, tmp_path / "assessment", task, sim, dict(domain="retail", model="mock"), "", env
    )
    assert result["evaluation"]["success"] is True
    assert result.get("native_reward") == expected_reward
    assert ("judge_usage" in result) == bool(assertions)
    assert ("native_evaluation_error" in result) == (expected_reward is None)


def _records_conversation(prefetch):
    """A scripted planner that authenticates, then answers; the prompts it saw and the native calls."""
    data = Path(DATA_DIR) / "tau2/domains/retail"
    if not (data / "db.json").exists():
        pytest.skip("Native retail data unavailable")
    rows = []

    def save(kind, value):
        rows.append(dict(kind=kind, value=value))

    env = environment(data, save=save)
    env.set_state(None, None, [])
    user = next(user for user in env.tools.db.users.values() if 2 <= len(user.orders) <= 5)
    lookup = f'    u = tool("retail.find_user_id_by_email", email={json.dumps(user.email)})\n'
    decisions = iter(
        [
            {"plan_source": "def run() -> bool:\n" + lookup + "    return True\n"},
            {"message": "Here is what I found."},
        ]
    )
    prompts = []

    class Scripted:
        def complete(self, messages, **kwargs):
            prompts.append(json.loads(messages[-1]["content"]))
            return {"choices": [{"message": {"content": json.dumps(next(decisions))}}]}

    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(domain_name="retail"),
        domain_name="retail",
        transport=Scripted(),
        save=save,
        subplans=True,
        prefetch=prefetch,
    )
    state = agent.get_init_state()
    message = UserMessage(role="user", content="Which orders do I have?")
    for _ in range(20):
        message, state = agent.generate_next_message(message, state)
        if not message.tool_calls:
            break
        message = env.get_response(message.tool_calls[0])
    assert message.content == "Here is what I found."
    native = [row["value"]["name"] for row in rows if row["kind"] == "native_call"]
    return user, prompts, native


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_the_worklist_names_the_profile_an_identity_lookup_points_to():
    user, prompts, native = _records_conversation(prefetch=False)
    assert native == ["find_user_id_by_email"]
    (lookup,) = prompts[1]["evidence"]
    assert prompts[1]["worklist"]["unread_records"] == {
        "records": [
            {
                "tool": "retail.get_user_details",
                "arguments": {"user_id": user.user_id},
                "named_in_event": lookup["event"],
            }
        ]
    }


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_with_prefetch_the_host_reads_the_profile_and_its_orders_before_the_planner():
    user, prompts, native = _records_conversation(prefetch=True)
    assert native == ["find_user_id_by_email", "get_user_details"] + ["get_order_details"] * len(
        user.orders
    )
    assert len(prompts) == 2 and "unread_records" not in prompts[1]["worklist"]
    # The planner's own plan keeps its outcome; the host's reads are not its steps.
    assert prompts[1]["worklist"]["last_plan"]["steps_run"] == [
        {"event": 1, "tool": "retail.find_user_id_by_email", "status": "success"}
    ]
