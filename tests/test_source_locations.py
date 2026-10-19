from dataclasses import replace

import pytest

from examples.airline.application import make_engine
from examples.airline.plans import CANCELLATION, INSPECT
from examples.airline.task import CANCEL as TASK
from soteria.authoring import parse_plan
from soteria.language.plan_encoding import plan_data, plan_from_data
from soteria.language.values import fingerprint, freeze
from soteria.planning import PlanPatch
from soteria.verification.dafny.plans import generate_plan


def test_source_spans_survive_serialization_and_reach_hierarchical_diagnostics():
    parsed = parse_plan(
        "def answer() -> int:\n    return 7\n", plan_id="app.answer", filename="answer.py"
    )
    assert parsed.plan.source_map == parsed.source_map
    restored = plan_from_data(plan_data(parsed.plan))
    assert restored.source_map[restored.entry]["file"] == "answer.py"
    engine, _ = make_engine()
    run = engine.start_session(TASK.id, {"reservation": "R1"})
    run.install_unverified_plan(CANCELLATION, {"reservation": "R1"})
    mapped = [
        origin for origin in run.compilation.origins if origin.plan == INSPECT.id and origin.span
    ]
    assert mapped and all(origin.invocation for origin in mapped)
    assert all(origin.span == INSPECT.source_map[origin.source_state] for origin in mapped)
    assert any(item["span"] for item in run.compilation.source_map["states"].values())
    program = generate_plan(
        engine.snapshot, CANCELLATION, TASK.id, {"reservation": "R1"}, {"reservation": "R1"}
    )
    assert any(
        program.source_map["states"][state]["span"]
        for state in program.source_map["assertions"].values()
    )


def test_metadata_cannot_be_mutated_and_focused_repairs_discard_stale_spans():
    parsed = parse_plan(
        "def answer() -> int:\n    return 7\n", plan_id="app.answer", filename="answer.py"
    )
    plan = parsed.plan
    patch = PlanPatch(fingerprint(plan_data(plan)), (plan.states[0],))
    assert not patch.apply(plan).source_map
    changed = replace(
        plan, source_map=freeze({plan.entry: {**plan.source_map[plan.entry], "file": "other.py"}})
    )
    assert fingerprint(plan_data(changed)) != fingerprint(plan_data(plan))
    assert plan.source_map[plan.entry]["file"] == "answer.py"


@pytest.mark.parametrize(
    "change", [{"line": True}, {"column": 0}, {"end_line": 1, "line": 2}, {"file": 7}]
)
def test_malformed_source_spans_are_rejected(change):
    plan = parse_plan("def answer() -> int:\n    return 7\n", plan_id="app.answer").plan
    with pytest.raises((TypeError, ValueError)):
        replace(plan, source_map={plan.entry: {**plan.source_map[plan.entry], **change}})
