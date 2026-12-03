"""Outcomes, cost and the timeline are computed from a saved attempt's files alone."""

import json

import pytest

pytest.importorskip("tau2")

from benchmarks.tau2_airline.report import run_report, table  # noqa: E402
from benchmarks.tau2_airline.timeline import review  # noqa: E402


def body(prompt, cached, completion):
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
    }
    return json.dumps({"choices": [{"message": {"content": "{}"}}], "usage": usage})


def request(identifier, tool, arguments):
    return {"id": identifier, "tool": "airline." + tool, "arguments": arguments}


def rejected(number):
    failure = {
        "kind": "policy",
        "subject": "tau2.cancel_eligibility.spec",
        "source_line": 2,
        "rule": "Cancellation requires business cabin.",
    }
    return {"number": number, "proved": False, "failures": [failure], "wall_seconds": 1.5}


ROWS = [
    ("conversation", {"role": "user", "content": "Cancel ABC123."}),
    ("model_request", {"number": 1, "actor": "agent", "request": {"messages": []}}),
    ("model_response", {"number": 1, "actor": "agent", "seconds": 2.0, "body": body(1000, 600, 100)}),
    ("proposal", {"number": 1, "source": "def run() -> bool:\n    return True\n", "plan_id": None}),
    ("verification", rejected(1)),
    ("proposal", {"number": 2, "source": None, "plan_id": "airline.cancel", "bindings": {}}),
    ("verification", {"number": 2, "proved": True, "failures": [], "wall_seconds": 2.5}),
    ("authorization", {"request": request("c1", "get_reservation_details", {}), "allowed": True, "checks": []}),
    ("native_call", {"id": "c1", "name": "get_reservation_details", "arguments": {}}),
    ("event", {"request": request("c1", "get_reservation_details", {}), "outcome": {"status": "success"}}),
    (
        "authorization",
        {
            "request": request("c2", "cancel_reservation", {}),
            "allowed": False,
            "checks": [{"id": "tau2.cancel_eligibility.spec", "status": "violated", "message": "no"}],
        },
    ),
    ("model_request", {"number": 2, "actor": "user_simulator", "request": {"messages": []}}),
    ("model_response", {"number": 2, "actor": "user_simulator", "seconds": 1.0, "body": body(500, 0, 50)}),
]


@pytest.fixture
def run(tmp_path):
    task = tmp_path / "tasks" / "7"
    task.mkdir(parents=True)
    config = {"model": "gpt-5.4-mini", "provider": "portkey", "task_ids": ["7", "9"], "subplans": True}
    (tmp_path / "configuration.json").write_text(json.dumps(config))
    result = {
        "task_id": "7",
        "status": "completed",
        "termination_reason": "user_stop",
        "native_reward": 0.0,
        "started_at": "2026-11-19T08:00:00+00:00",
        "finished_at": "2026-11-19T08:00:30+00:00",
        "evaluation": {"utility": True, "conformance": True, "issues": [], "unknown": []},
        "usage": {"reported_cost_usd": None},
    }
    (task / "result.json").write_text(json.dumps(result))
    with (task / "journal.jsonl").open("w") as stream:
        for sequence, (kind, value) in enumerate(ROWS, 1):
            row = dict(sequence=sequence, time="2026-11-19T08:00:00+00:00", kind=kind, value=value)
            stream.write(json.dumps(row) + "\n")
    return tmp_path


def test_report_gives_the_prototypes_outcomes_and_both_costs(run):
    report = run_report(run)
    assert report["summary"]["tasks"] == 1  # Task 9 was not attempted.
    task = report["tasks"][0]
    assert (task["db_match"], task["conformance"], task["utility"]) == (True, True, True)
    assert task["seconds"] == {"total": 30.0, "model": 3.0, "verification": 4.0}
    assert task["tokens"]["agent"]["input"] == 1000 and task["tokens"]["user_simulator"]["output"] == 50
    assert task["tokens"]["total"] == {
        "calls": 2, "input": 1500, "cached_input": 600, "output": 150, "reasoning": 0, "seconds": 3.0
    }
    # Input 0.75, cached input 0.075, output 4.50 dollars per million tokens.
    assert task["cost_usd"]["list_price"] == pytest.approx((1500 * 0.75 + 150 * 4.5) / 1e6)
    assert task["cost_usd"]["with_cached_input"] == pytest.approx(
        (900 * 0.75 + 600 * 0.075 + 150 * 4.5) / 1e6
    )
    assert task["plans"]["proposed"] == 2 and task["plans"]["proved"] == 1
    assert task["plans"]["library_proposals"] == ["airline.cancel"]
    assert task["tool_calls"] == {"total": 1, "writes": 0}
    assert "| 7 | user_stop | True | True | True |" in table(report)


def test_timeline_shows_verdicts_feedback_and_monitor_decisions(run):
    lines, summary = review(run / "tasks" / "7")
    text = "\n".join(lines)
    assert "REJECTED #1 in 1.5 s" in text and "cancel_eligibility at line 2" in text
    assert "VERIFIED #2 in 2.5 s" in text and "PROPOSE #2: airline.cancel" in text
    assert "CALL cancel_reservation({}): BLOCKED" in text
    assert summary["proposals"] == 2 and summary["proved"] == 1 and summary["rejected"] == 1
    assert summary["rejected_rules"] == {"cancel_eligibility": 1}
    assert summary["repair_chains"] == [
        {"attempts": 2, "outcome": "proved", "rules": ["cancel_eligibility"]}
    ]
    assert summary["blocked_by_monitor"] == ["cancel_reservation"]
    assert summary["verification_seconds"] == {"total": 4.0, "largest": 2.5}
