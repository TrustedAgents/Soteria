import json
import os
from pathlib import Path

import pytest

pytest.importorskip("tau2")
from tau2.data_model.message import UserMessage
from tau2.utils import DATA_DIR

from benchmarks.tau2_airline.agent import Agent, State
from benchmarks.tau2_airline.bridge import make_engine
from benchmarks.tau2_airline.catalog import TOOLS
from benchmarks.tau2_airline.evaluate import audit
from benchmarks.tau2_airline.native import environment
from benchmarks.tau2_airline.recording import Recorder, read_journal


class Scripted:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kwargs):
        choices = [
            {"plan_id": "airline.inspect_reservation", "bindings": {"reservation_id": "EHGLP3"}},
            {"message": "I have checked your reservation."},
        ]
        choice = choices[self.calls]
        self.calls += 1
        return {"choices": [{"message": {"content": json.dumps(choice)}}]}


def test_record_pages_and_scalar_retrieval_cover_the_live_decision_shape():
    agent = object.__new__(Agent)
    evidence = dict(
        event=1,
        tool="airline.get_reservation_details",
        arguments={"reservation_id": "R"},
        raw={"insurance": "no"},
        normalized={"insurance": "no", "passengers": [], "total_baggages": 2},
        status="success",
    )
    state = State(events=[evidence])
    page = agent.retrieve({"event": 1, "path": [], "offset": 0, "limit": 5}, state)
    assert page["value"]["normalized"] == evidence["normalized"]
    assert page["total"] == 6 and page["next_offset"] == 5
    assert (
        agent.retrieve({"event": 1, "path": ["normalized"], "offset": 0, "limit": 20}, state)[
            "value"
        ]
        == evidence["normalized"]
    )
    assert agent.retrieve(
        {"event": 1, "path": ["normalized", "total_baggages"], "offset": 0, "limit": 5}, state
    ) == {"value": 2, "complete": True}
    with pytest.raises(ValueError, match="scalar"):
        agent.retrieve(
            {"event": 1, "path": ["normalized", "total_baggages"], "offset": 1, "limit": 5}, state
        )


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_native_wire_roundtrip_executes_four_plan_steps_with_two_model_decisions(tmp_path):
    data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    save = Recorder(tmp_path)
    env = environment(data, save=save)
    assert set(TOOLS) == {t.name for t in env.get_tools()}
    env.set_state(None, None, [])
    model = Scripted()
    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(),
        transport=model,
        save=save,
    )
    state = agent.get_init_state()
    message = UserMessage(role="user", content="Please inspect reservation EHGLP3.")
    for _ in range(5):
        reply, state = agent.generate_next_message(message, state)
        if reply.tool_calls:
            assert len(reply.tool_calls) == 1
            message = env.get_response(reply.tool_calls[0])
        else:
            assert reply.content == "I have checked your reservation."
            break
    assert model.calls == 2
    assert len(agent.bridge.session.history) == 4
    assert agent.bridge.session.before_finish().allowed
    rows = list(read_journal(tmp_path / "journal.jsonl"))
    score = audit(rows)
    assert score["conformance"] is True, score
    corrupted = json.loads(json.dumps(rows))
    next(r for r in corrupted if r["kind"] == "event")["value"]["outcome"]["result"]["user_id"] = (
        "wrong-user"
    )
    assert audit(corrupted)["conformance"] is False
    assert audit([r for r in rows if r["kind"] != "native_reply"])["conformance"] is None
