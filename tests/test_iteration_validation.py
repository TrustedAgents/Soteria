from dataclasses import replace

import pytest

from soteria.language.expressions import Variable, literal
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import Binding, ForEach, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.validation import PlanValidationError, validate_library, validate_plan

INTS = SequenceType(Primitive.INT)
BODY = PlanDefinition(
    "batch.identity",
    "done",
    (State("done", terminal=Terminal.ACCEPT, output=Variable("value")),),
    parameters=RecordType((("value", Primitive.INT), ("position", Primitive.INT))),
    result=Primitive.INT,
)


def batch(collection=None, **kwargs):
    action = ForEach(
        BODY.id,
        Variable("values") if collection is None else collection,
        (Binding("value", Variable("item")), Binding("position", Variable("index"))),
        bind="answers",
        **kwargs,
    )
    return PlanDefinition(
        "batch.run",
        "start",
        (
            State("start", (Transition("iterate", "done", action=action),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("answers")),
        ),
        parameters=RecordType((("values", INTS),)),
        variables=RecordType((("answers", INTS),)),
        result=INTS,
    )


def test_iteration_returns_a_sequence_and_binds_items_only_inside_body_arguments():
    plan = batch(max_items=2)
    analysis = validate_plan(plan, {}, {BODY.id: BODY})
    assert dict(analysis.available)["done"] == {"values", "answers"}
    action = next(s for s in plan_data(plan)["states"] if s["id"] == "start")["transitions"][0][
        "action"
    ]
    assert action["kind"] == "foreach" and action["max_items"] == 2
    changed = replace(
        plan,
        states=(plan.states[0], State("done", terminal=Terminal.ACCEPT, output=Variable("item"))),
    )
    with pytest.raises(PlanValidationError, match="invalid_expression"):
        validate_plan(changed, {}, {BODY.id: BODY})
    with pytest.raises(PlanValidationError, match="Result binding has the wrong type"):
        validate_plan(
            replace(plan, variables=RecordType((("answers", Primitive.INT),))), {}, {BODY.id: BODY}
        )


def test_collection_requires_available_sequence_and_names_cannot_shadow():
    for collection, message in (
        (literal(1), "requires a sequence"),
        (Variable("answers"), "unbound_variable"),
    ):
        with pytest.raises(PlanValidationError, match=message):
            validate_plan(batch(collection), {}, {BODY.id: BODY})
    with pytest.raises(PlanValidationError, match="cannot shadow"):
        validate_plan(batch(item="values"), {}, {BODY.id: BODY})
    with pytest.raises(PlanValidationError, match="Unknown subplan"):
        validate_plan(batch(), {})


@pytest.mark.parametrize("bound", [-1, True, 1.5])
def test_invalid_iteration_bounds_are_not_coerced(bound):
    with pytest.raises(ValueError, match="nonnegative integer"):
        batch(max_items=bound)


def test_zero_bound_is_valid_and_body_dependency_still_cannot_be_recursive():
    plan = batch(max_items=0)
    assert validate_library({plan.id: plan, BODY.id: BODY}, {}) == (BODY.id, plan.id)
    recursive = replace(plan, id=BODY.id)
    # A separate matching body signature keeps this a dependency error.
    action = ForEach(recursive.id, Variable("values"), (Binding("values", Variable("values")),))
    recursive = replace(
        recursive,
        states=(
            State("start", (Transition("recurse", "done", action=action),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("values")),
        ),
    )
    with pytest.raises(PlanValidationError, match="acyclic"):
        validate_library({recursive.id: recursive}, {})
