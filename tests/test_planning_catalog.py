import pytest

from examples.airline.application import make_engine
from examples.airline.plans import CANCELLATION, INSPECT
from examples.airline.task import CANCEL as TASK
from examples.airline.tools import CANCEL
from soteria import CallRequest, SessionError
from soteria.guidance.rendering import TokenBudget
from soteria.language.plan_encoding import plan_data


def test_task_relevant_interfaces_include_dependencies_without_repeating_bodies():
    engine, _ = make_engine()
    run = engine.start_session(TASK.id, {"reservation": "R1"})
    result = run.retrieve("plans", 10000).data["value"]
    assert {item["id"] for item in result} == {CANCELLATION.id, INSPECT.id}
    assert all("states" not in item for item in result)
    assert {item["id"] for item in result if item["recommended"]} == {CANCELLATION.id}
    assert run.retrieve(f"plan:{CANCELLATION.id}", 10000).data["value"] == plan_data(CANCELLATION)
    assert run.retrieve(f"plan-interface:{CANCELLATION.id}", 10000).data["value"][
        "dependencies"
    ] == (INSPECT.id,)


def test_catalog_expansion_is_budgeted_and_never_changes_enforced_policies():
    engine, _ = make_engine()
    run = engine.start_session(TASK.id, {"reservation": "R1"})
    page = run.retrieve("plans", TokenBudget(200, len))
    assert page.data["needs_expansion"]
    policies = run.retrieve("policies", 10000).data["value"]
    assert len(policies) == 2
    assert run.retrieve(policies[0]["definition_ref"], 10000).data["value"]["specifications"]
    assert run.retrieve(f"tool:{CANCEL.id}", 10000).data["value"]["id"] == CANCEL.id
    run.install_unverified_plan(CANCELLATION, {"reservation": "R1"})
    assert not run.before_call(CallRequest("early", CANCEL.id, {"reservation": "R1"})).allowed
    for reference in ("plan:app.absent", "policy:airline.read_only"):
        with pytest.raises(SessionError, match="absent"):
            run.retrieve(reference)
