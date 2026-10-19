from dataclasses import replace
from types import SimpleNamespace

import pytest

from soteria import TaskType, load_configuration
from soteria.language.expressions import Variable, literal
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import Binding, Invoke, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.language.validation import PlanValidationError, validate_library, validate_plan

CHILD = PlanDefinition(
    "app.echo",
    "done",
    (State("done", terminal=Terminal.ACCEPT, output=Variable("x")),),
    parameters=RecordType((("x", Primitive.INT),)),
    result=Primitive.INT,
)


def parent(action=None):
    return PlanDefinition(
        "app.parent",
        "start",
        (
            State(
                "start",
                (
                    Transition(
                        "invoke",
                        "done",
                        action=action or Invoke(CHILD.id, (Binding("x", literal(7)),), "answer"),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("answer")),
        ),
        variables=RecordType((("answer", Primitive.INT),)),
        result=Primitive.INT,
    )


def test_invocation_signature_return_type_and_canonical_identity():
    value = parent()
    analysis = validate_plan(value, {}, {CHILD.id: CHILD})
    assert "answer" in dict(analysis.available)["done"]
    encoded = next(state for state in plan_data(value)["states"] if state["id"] == "start")
    assert encoded["transitions"][0]["action"]["kind"] == "invoke"
    assert encoded["transitions"][0]["action"]["plan"] == CHILD.id
    with pytest.raises(PlanValidationError, match="Unknown subplan"):
        validate_plan(value, {})
    with pytest.raises(PlanValidationError, match="type_mismatch"):
        validate_plan(
            parent(Invoke(CHILD.id, (Binding("x", literal(True)),), "answer")),
            {},
            {CHILD.id: CHILD},
        )


def test_recursive_library_references_are_rejected_before_execution():
    first = parent()
    recursive = replace(
        CHILD,
        entry="start",
        states=(
            State("start", (Transition("cycle", "done", action=Invoke(first.id, (), "answer")),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("answer")),
        ),
        variables=RecordType((("answer", Primitive.INT),)),
    )
    with pytest.raises(PlanValidationError, match="acyclic"):
        validate_library({first.id: first, CHILD.id: recursive}, {})


def test_independent_libraries_can_reference_each_other_without_registration_implying_proof():
    first = SimpleNamespace(namespace="app.children", version="1", types=(), plans=(CHILD,))
    second = SimpleNamespace(namespace="app.parents", version="1", types=(), plans=(parent(),))
    snapshot = load_configuration(plans=(first, second), task_types=(TaskType("app.task"),))
    assert len(snapshot.plans) == 2
    assert validate_library({plan.id: plan for plan in snapshot.plans}, {}) == (
        CHILD.id,
        "app.parent",
    )
