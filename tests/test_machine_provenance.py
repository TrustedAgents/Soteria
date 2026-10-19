from dataclasses import replace

from test_machine import LOOKUP, TOOLS, contact_plan

from soteria.authoring import (
    Binding,
    Call,
    ChoiceMode,
    Field,
    Operation,
    Operator,
    PlanDefinition,
    Primitive,
    RecordType,
    State,
    Terminal,
    Transition,
    Variable,
    literal,
)
from soteria.guidance.machine import PlanMachine
from soteria.runtime.provenance import evidence_from_data


def test_observation_copies_retain_call_identity_and_computation():
    plan = contact_plan()
    plan = replace(
        plan,
        states=(
            replace(
                plan.states[0],
                transitions=(
                    replace(
                        plan.states[0].transitions[0],
                        updates=(
                            Binding(
                                "found", Operation(Operator.ADD, (Variable("found"), literal(1)))
                            ),
                        ),
                    ),
                ),
            ),
            plan.states[1],
            plan.states[3],
        ),
    )
    machine = PlanMachine(plan, TOOLS)
    candidate = machine.match(machine.start({"id": 7}), LOOKUP.id, {"id": 7}).candidates[0]
    config = machine.advance(candidate, 7, "read")
    assert config.bindings["found"] == 8
    recipe = evidence_from_data(config.provenance["found"])
    assert isinstance(recipe.expression, Operation)
    assert recipe.sources[0][1].call_id == "read"
    stale = machine.invalidate((config,), {"read"})[0]
    assert "found" not in stale.bindings
    assert stale.provenance == config.provenance and stale.path == config.path


def test_equal_values_from_distinct_result_fields_do_not_merge():
    tool = replace(
        LOOKUP,
        parameters=RecordType(),
        result=RecordType((("left", Primitive.INT), ("right", Primitive.INT))),
    )
    plan = PlanDefinition(
        "app.origin",
        "read",
        (
            State("read", (Transition("read", "choose", action=Call(tool.id, (), "result")),)),
            State(
                "choose",
                tuple(
                    Transition(
                        name, "done", updates=(Binding("x", Field(Variable("result"), name)),)
                    )
                    for name in ("left", "right")
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("done", terminal=Terminal.ACCEPT, output=Variable("x")),
        ),
        variables=RecordType((("result", tool.result), ("x", Primitive.INT))),
        result=Primitive.INT,
    )
    machine = PlanMachine(plan, {tool.id: tool})
    candidate = machine.match(machine.start({}), tool.id, {}).candidates[0]
    frontier = machine.close((machine.advance(candidate, {"left": 7, "right": 7}, "read"),))
    assert len(frontier) == 2
    assert {machine.accepted(config) for config in frontier} == {7}
    assert frontier[0].provenance != frontier[1].provenance
