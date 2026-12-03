import json

import pytest

from benchmarks.model_provider import decode_decision
from soteria.agent.evidence import RankEvidence
from soteria.agent.prompting import write_receipt


def test_rank_across_result_shapes_with_stable_ties_and_retrievable_positions():
    results = {
        1: {"rows": [{"id": "single", "size": 0.3}, {"id": "large", "size": 5}]},
        2: [[{"size": 0.1}, {"size": 0.2}], [{"size": 0}]],
    }
    sources = [
        {"event": 1, "path": ["rows"], "by": ["size"]},
        {"event": 2, "path": [], "by": ["*", "size"]},
    ]
    decision = decode_decision(json.dumps({"rank": {"sources": sources, "offset": 1, "limit": 2}}))
    page = decision.evaluate(results.__getitem__)
    assert page == {
        "rows": [
            {"score": 0.3, "event": 1, "path": ["rows", 0], "value": results[1]["rows"][0]},
            {"score": 0.3, "event": 2, "path": [0], "value": results[2][0]},
        ],
        "total": 4,
        "next_offset": 3,
    }
    reversed_page = RankEvidence(sources, descending=True).evaluate(results.__getitem__)
    assert [row["score"] for row in reversed_page["rows"]] == [5, 0.3, 0.3, 0]


def test_rank_reports_missing_or_nonnumeric_values_even_outside_the_requested_page():
    decision = RankEvidence([{"event": 1, "path": [], "by": ["n"]}], limit=1)
    for bad in ({}, {"n": "1"}, {"n": True}, {"n": float("nan")}):
        with pytest.raises(ValueError, match="Event 1, item 1"):
            decision.evaluate(lambda _: [{"n": 0}, bad])


def test_large_ranked_items_keep_the_exact_location():
    page = RankEvidence([{"event": 2, "path": ["docs"], "by": ["size"]}]).evaluate(
        lambda _: {"docs": [{"size": 1, "text": "x" * 2000}]}
    )
    assert page["rows"] == [
        {"event": 2, "path": ["docs", 0], "score": 1, "retrieve_required": True}
    ]


@pytest.mark.parametrize(
    "query",
    [
        {"event": True, "path": [], "by": []},
        {"event": 1, "path": [-1], "by": []},
        {"event": 1, "path": [], "by": ["*", "*"]},
        {"event": 1, "path": "data", "by": []},
    ],
)
def test_invalid_sources_fail_explicitly(query):
    with pytest.raises(ValueError):
        RankEvidence([query])


def test_repeated_sources_cannot_double_count_candidates():
    source = {"event": 1, "path": [], "by": []}
    with pytest.raises(ValueError, match="Duplicate"):
        RankEvidence([source, source])


def test_receipts_are_bounded_and_show_observed_values_even_when_arguments_differ():
    args = {"id": 2, "state": "enabled", "contents": "wanted"}
    actual = {"id": 2, "state": "pending", "contents": "x" * 1500}
    assert write_receipt(args, actual) == {
        "result_fields": {"id": 2, "state": "pending"},
        "retrieve_required": True,
    }
    assert write_receipt(args, False) == {"result": False}


def test_reference_runner_counts_rank_as_retrieval_and_preserves_event_references():
    from soteria import (
        Effects,
        Primitive,
        RecordType,
        SequenceType,
        Soteria,
        TaskType,
        ToolDefinition,
    )
    from soteria.adapters.execution import CallableExecutor
    from soteria.agent import Agent
    from soteria.agent.protocol import AgentLimits, DecisionResponse, ProposeCall
    from soteria.authoring import parse_plan
    from soteria.telemetry import TokenUsage

    read = ToolDefinition(
        "app.sizes", RecordType(), SequenceType(Primitive.INT), effects=Effects((), ())
    )

    class Catalog:
        namespace, version, types, tools = "app.tools", "1", (), (read,)

    engine = Soteria(
        tools=(Catalog(),),
        task_types=(TaskType("app.task"),),
        executor=CallableExecutor((read,), {read.id: lambda: [8, 3]}),
    )
    session = engine.start_session("app.task")
    plan = parse_plan(
        'def run() -> bool:\n    a = tool("app.sizes")\n    b = tool("app.sizes")\n    return True\n',
        plan_id="app.check",
        tools={read.id: read},
    ).plan
    session.install_unverified_plan(plan, {})
    rank = RankEvidence([{"event": 1, "path": [], "by": []}])

    class Planner:
        def __init__(self):
            self.decisions = iter([ProposeCall(read.id, {}), rank, rank])
            self.observations = []

        def decide(self, observation):
            self.observations.append(observation)
            return DecisionResponse(next(self.decisions), TokenUsage(2, 2))

    planner = Planner()
    result = Agent(engine, planner, limits=AgentLimits(retrievals=1)).run(session)
    assert len(session.history) == 1 and result.metrics.retrievals == 1
    assert result.message == "Retrieval limit reached"
    rows = planner.observations[-1].feedback.data["value"]["rows"]
    assert [row["value"] for row in rows] == [3, 8]
    for row in rows:
        original = session.retrieve(row["event_ref"], path=("outcome", "result", *row["path"]))
        assert original.data["value"] == row["value"]
