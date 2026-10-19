from dataclasses import replace

import pytest

from soteria.language.expressions import Field, Operation, Operator, Variable, literal
from soteria.language.plan_encoding import plan_data, plan_from_data
from soteria.language.plans import (
    Binding,
    Decide,
    DecisionSpec,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.language.validation import PlanValidationError, validate_library, validate_plan

SPEC = DecisionSpec(
    "app.select",
    RecordType((("minimum", Primitive.INT),)),
    Primitive.INT,
    PlanContract(
        ensures=Operation(Operator.GE, (Variable("result"), Field(Variable("args"), "minimum")))
    ),
    "Choose an integer meeting the lower bound",
)
PLAN = PlanDefinition(
    "app.decision",
    "choose",
    (
        State(
            "choose",
            (
                Transition(
                    "choose",
                    "done",
                    action=Decide(SPEC, (Binding("minimum", literal(3)),), "selection"),
                ),
            ),
        ),
        State("done", terminal=Terminal.ACCEPT, output=Variable("selection")),
    ),
    variables=RecordType((("selection", Primitive.INT),)),
    result=Primitive.INT,
)


def test_decision_contract_is_typed_and_roundtrip_preserves_the_entire_specification():
    validate_plan(PLAN, {})
    assert plan_data(plan_from_data(plan_data(PLAN))) == plan_data(PLAN)


@pytest.mark.parametrize(
    "change",
    [
        {"parameters": RecordType()},
        {"result": Primitive.BOOL},
        {"contract": PlanContract(ensures=literal(1))},
    ],
)
def test_bad_decision_contracts_are_rejected_at_declaration(change):
    with pytest.raises((TypeError, ValueError)):
        replace(SPEC, **change)


def test_arguments_and_return_bindings_are_checked_before_any_decision_is_accepted():
    wrong = replace(
        PLAN,
        states=(
            State(
                "choose",
                (
                    Transition(
                        "choose",
                        "done",
                        action=Decide(SPEC, (Binding("minimum", literal(True)),), "selection"),
                    ),
                ),
            ),
            PLAN.states[1],
        ),
    )
    with pytest.raises(PlanValidationError, match="type_mismatch"):
        validate_plan(wrong, {})
    with pytest.raises(PlanValidationError, match="Result binding has the wrong type"):
        validate_plan(replace(PLAN, variables=RecordType((("selection", Primitive.STRING),))), {})


def test_same_decision_identity_cannot_resolve_to_conflicting_specs_across_libraries():
    changed = replace(SPEC, contract=PlanContract())
    second = replace(
        PLAN,
        id="app.second",
        states=(
            State(
                "choose",
                (
                    Transition(
                        "choose",
                        "done",
                        action=Decide(changed, (Binding("minimum", literal(3)),), "selection"),
                    ),
                ),
            ),
            PLAN.states[1],
        ),
    )
    with pytest.raises(PlanValidationError, match="Conflicting decision"):
        validate_library({PLAN.id: PLAN, second.id: second}, {})
