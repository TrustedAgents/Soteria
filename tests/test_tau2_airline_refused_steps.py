"""A step the tool or the monitor refuses goes back to the planner; it is not retried."""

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
from benchmarks.tau2_airline.native import environment
from benchmarks.tau2_airline.recording import Recorder, read_journal

pytestmark = pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")

USER, CARD = "mei_hernandez_8984", "credit_card_6082923"
FLIGHTS = [
    {"flight_number": "HAT003", "date": "2024-05-22"},
    {"flight_number": "HAT140", "date": "2024-05-22"},
]


def booking(amount):
    return {
        "plan_id": "airline.book_oneway",
        "bindings": {
            "user_id": USER,
            "origin": "LAS",
            "destination": "DFW",
            "date": "2024-05-22",
            "cabin": "economy",
            "flights": FLIGHTS,
            "passengers": [{"first_name": "Mei", "last_name": "Hernandez", "dob": "1981-01-11"}],
            "payment_methods": [{"payment_id": CARD, "amount": amount}],
            "total_baggages": 0,
            "nonfree_baggages": 0,
            "insurance": "no",
        },
    }


class Planner:
    """Returns scripted decisions and keeps the prompts it was given."""

    def __init__(self, decisions):
        self.decisions, self.prompts = list(decisions), []

    def complete(self, messages, **kwargs):
        self.prompts.append(json.loads(messages[1]["content"]))
        choice = self.decisions.pop(0)
        if callable(choice):
            choice = choice(self.prompts[-1])
        return {"choices": [{"message": {"content": json.dumps(choice)}}]}


def converse(tmp_path, decisions, review=False):
    data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    save = Recorder(tmp_path)
    env = environment(data, save=save)
    env.set_state(None, None, [])
    planner = Planner(decisions)
    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(),
        transport=planner,
        save=save,
        subplans=True,
        review=review,
    )
    state = agent.get_init_state()
    message = UserMessage(role="user", content="Yes, book it.")
    replies = []
    for _ in range(40):
        reply, state = agent.generate_next_message(message, state)
        if not reply.tool_calls:
            replies.append(reply.content)
            if not planner.decisions:
                break
            message = UserMessage(role="user", content="Go on.")
            continue
        message = env.get_response(reply.tool_calls[0])
    return env, agent, planner, replies


def price(env):
    return sum(
        env.tools.db.flights[f["flight_number"]].dates[f["date"]].prices["economy"] for f in FLIGHTS
    )


def calls(agent, name):
    return [
        event.outcome.status.value
        for event in agent.bridge.session.history
        if event.request.tool == "airline." + name
    ]


def test_a_write_the_tool_rejects_is_shown_to_the_planner_and_not_sent_again(tmp_path):
    def compare(prompt):
        assert prompt["feedback"] is None
        source = next(e for e in prompt["evidence"] if e["tool"] == "airline.search_onestop_flight")
        return {
            "rank": {
                "sources": [
                    {"event": source["event"], "path": [], "by": ["*", "prices", "economy"]}
                ]
            }
        }

    env, agent, planner, replies = converse(
        tmp_path,
        [
            booking(1),
            {"message": "The amount was wrong; nothing was booked."},
            compare,
            {"action_id": "missing"},
            {"message": "The original attempt is still on hold."},
        ],
    )
    # One attempt, rejected before anything changed, and no second one.
    assert calls(agent, "book_reservation") == ["failed"]
    assert replies == [
        "The amount was wrong; nothing was booked.",
        "The original attempt is still on hold.",
    ]
    refused = planner.prompts[1]["feedback"]
    assert refused["step_refused_by_tool"]["tool"] == "airline.book_reservation"
    assert "Payment amount does not add up" in refused["error"]
    assert all(p["worklist"]["last_plan"]["outcome"] == "refused" for p in planner.prompts[1:])
    assert planner.prompts[-1]["worklist"]["last_plan"]["refusal"] == {
        "event": refused["step_refused_by_tool"]["event"]
    }
    page = planner.prompts[3]["feedback"]["retrieved"]["value"]
    assert page["total"] > 0
    assert all(
        row["score"] == sum(leg["prices"]["economy"] for leg in row["value"])
        for row in page["rows"]
    )
    assert "error" in planner.prompts[-1]["feedback"]
    assert not any(
        row["kind"] == "call_blocked" for row in read_journal(tmp_path / "journal.jsonl")
    )


def test_a_retry_the_monitor_blocks_is_feedback_and_a_corrected_plan_then_runs(tmp_path):
    def again(prompt):
        # The planner insists on the refused step.
        return {"action_id": prompt["worklist"]["actions"][0]["id"]}

    data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
    total = price(environment(data))
    env, agent, planner, replies = converse(
        tmp_path,
        [
            booking(1),
            again,
            {"message": "I can correct the amount."},
            booking(total),
            {"message": "Booked."},
        ],
    )
    assert replies == ["I can correct the amount.", "Booked."]
    # The retry never reached the tool: the evidence it rested on was stale.
    assert calls(agent, "book_reservation") == ["failed", "success"]
    blocked = planner.prompts[2]["feedback"]
    assert blocked["step_refused_by_monitor"]["tool"] == "airline.book_reservation"
    assert blocked["rules"] and all(rule["status"] == "violated" for rule in blocked["rules"])
    assert planner.prompts[3]["feedback"] is None
    assert planner.prompts[3]["worklist"]["last_plan"]["refusal"]["rules"] == [
        r["id"] for r in blocked["rules"]
    ]
    rows = list(read_journal(tmp_path / "journal.jsonl"))
    assert [row["value"]["allowed"] for row in rows if row["kind"] == "authorization"].count(
        False
    ) == 1
    assert sum(row["kind"] == "call_blocked" for row in rows) == 1
    authorizations = [row["value"] for row in rows if row["kind"] == "authorization"]
    for decision in authorizations:
        checks = decision["all_checks"]
        assert checks
        assert decision["allowed"] == all(
            not c["required_now"] or c["status"] == "satisfied" for c in checks
        )
    completed = [row["value"] for row in rows if row["kind"] == "after_call_checks"]
    assert [v["id"] for v in completed] == [
        v["request"]["id"] for v in authorizations if v["allowed"]
    ]
    assert all(v["checks"] for v in completed)
    # Nothing that ran broke a rule.
    assert audit(rows)["conformance"] is True
    booked = env.tools.db.reservations[env.tools.db.users[USER].reservations[-1]]
    assert [f.flight_number for f in booked.flights] == ["HAT003", "HAT140"]
    # The planner is told what became of the plan it proposed last.
    last = planner.prompts[-1]["worklist"]["last_plan"]
    assert last["proposed"]["plan_id"] == "airline.book_oneway" and last["outcome"] == "completed"
    assert [step["status"] for step in last["steps_run"]][-1] == "success"
    assert last["steps_run"][-1]["tool"] == "airline.book_reservation"
    assert last["steps_run"][-1]["receipt"]["result"]["reservation_id"] == booked.reservation_id
    assert all("receipt" not in step for step in last["steps_run"][:-1])
    # While the first plan's write stood refused, its report said so.
    stalled = planner.prompts[1]["worklist"]["last_plan"]
    assert stalled["steps_run"][-1]["status"] == "failed" and stalled["outcome"] != "completed"


def test_a_message_after_a_write_is_checked_against_the_receipt_when_reviews_are_on(tmp_path):
    data = Path(DATA_DIR) / "tau2" / "domains" / "airline"
    if not (data / "db.json").exists():
        pytest.skip("Original tau2 airline data unavailable")
    save = Recorder(tmp_path)
    env = environment(data, save=save)
    env.set_state(None, None, [])
    said = {"message": "Your cabin is now economy."}
    planner = Planner(
        [said, said, {"message": "Your cabin is still business."}, said, {"unchanged": True}]
    )
    actors = []
    complete = planner.complete
    planner.complete = lambda messages, **options: (
        actors.append((options["actor"], len(messages))),
        complete(messages, **options),
    )[1]
    agent = Agent(
        tools=env.get_tools(),
        domain_policy=env.get_policy(),
        engine=make_engine(),
        transport=planner,
        save=save,
        subplans=True,
        review=True,
    )
    state = agent.get_init_state()

    def turn():
        reply, _ = agent.generate_next_message(UserMessage(role="user", content="Go on."), state)
        return reply.content

    # No write has been made: the message is sent as written, with no second request.
    assert turn() == "Your cabin is now economy." and actors == [("agent", 2)]
    # After a write, the message is checked against its receipt first.
    agent.last_plan = {
        "proposed": "your plan segment",
        "steps_run": [
            {"event": 1, "tool": "airline.update_reservation_flights", "status": "success",
             "receipt": {"result_fields": {"cabin": "business"}}}
        ],
    }
    assert turn() == "Your cabin is still business."
    assert turn() == "Your cabin is now economy."  # The check found nothing to correct.
    assert actors[1:] == [("agent", 2), ("agent_review", 4), ("agent", 2), ("agent_review", 4)]
    sent = [item["content"] for item in state.conversation if item["role"] == "assistant"]
    assert sent[1] == "Your cabin is still business."
    reviews = [
        row["value"]
        for row in read_journal(tmp_path / "journal.jsonl")
        if row["kind"] == "message_review"
    ]
    assert [item["changed"] for item in reviews] == [True, False]


def test_a_question_the_records_answer_goes_back_to_the_planner_with_the_recorded_value(tmp_path):
    def point(prompt):
        profile = next(e for e in prompt["evidence"] if e["tool"] == "airline.get_user_details")
        return {
            "asks_for_recorded": [
                {"what": "date of birth", "event": profile["event"], "path": ["raw", "dob"]}
            ]
        }

    env, agent, planner, replies = converse(
        tmp_path,
        [
            {"plan_id": "airline.user_reservations", "bindings": {"user_id": USER}},
            {"message": "What is your date of birth?"},
            point,
            {"message": "I have your date of birth on file. Which flight would you like?"},
        ],
        review=True,
    )
    # The first message was never sent; the second was, without a second check this turn.
    assert replies == ["I have your date of birth on file. Which flight would you like?"]
    told = planner.prompts[-1]["feedback"]["records_already_hold"]
    assert told == [
        {"what": "date of birth", "event": 1, "path": ["raw", "dob"],
         "value": env.tools.db.users[USER].dob}
    ]
    assert not planner.decisions
