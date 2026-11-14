"""Shared verification blocks retain incoming state without duplicating suffixes."""

# ruff: noqa: F811
from types import SimpleNamespace

import pytest
from test_dafny_plans import runner  # noqa: F401, F811

from soteria import (
    Effects,
    Policy,
    Specification,
    TaskType,
    ToolContract,
    ToolDefinition,
    load_configuration,
)
from soteria.interfaces.policies import CheckPhase
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
    literal,
)
from soteria.language.plans import (
    Binding,
    Call,
    ChoiceMode,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.verification.dafny.plans import generate_plan


def diamond(count):
    return PlanDefinition(
        "graph.diamond",
        "s0",
        tuple(
            State(
                f"s{i}",
                (Transition(f"a{i}", f"s{i + 1}"), Transition(f"b{i}", f"s{i + 1}")),
                ChoiceMode.NONDETERMINISTIC,
            )
            for i in range(count - 1)
        )
        + (State(f"s{count - 1}", terminal=Terminal.ACCEPT),),
    )


def test_shared_suffix_size_is_linear_and_exceeds_old_expansion_ceiling(runner):
    snapshot = load_configuration(task_types=(TaskType("graph.task"),))
    programs = [generate_plan(snapshot, diamond(n), "graph.task", {}) for n in (12, 13, 64)]
    assert len(programs[2].source) < 6 * len(programs[0].source)
    assert len(programs[0].source) < 12000
    for program in programs[:2]:
        report = runner.verify(program)
        assert report.proved, report.diagnostics


@pytest.mark.parametrize("unsafe", [False, True])
def test_join_retains_different_incoming_values(runner, unsafe):
    tool = ToolDefinition(
        "graph.send",
        RecordType((("x", Primitive.INT),)),
        Primitive.UNIT,
        ToolContract(requires=Operation(Operator.GE, (Field(Variable("args"), "x"), literal(0)))),
        Effects((), ()),
    )
    snapshot = load_configuration(
        tools=(SimpleNamespace(namespace="graph.tools", version="1", types=(), tools=(tool,)),),
        task_types=(TaskType("graph.task"),),
    )
    plan = PlanDefinition(
        "graph.values",
        "start",
        (
            State(
                "start",
                (
                    Transition("a", "join", updates=(Binding("x", literal(2)),)),
                    Transition("b", "join", updates=(Binding("x", literal(-1 if unsafe else 3)),)),
                ),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State(
                "join",
                (Transition("send", "done", action=Call(tool.id, (Binding("x", Variable("x")),))),),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.INT),)),
    )
    report = runner.verify(generate_plan(snapshot, plan, "graph.task", {}))
    assert report.proved is (not unsafe), report.diagnostics


@pytest.mark.parametrize("unsafe", [False, True])
def test_join_does_not_borrow_a_predecessors_trace_length(runner, unsafe):
    tool = ToolDefinition("graph.read", RecordType(), Primitive.UNIT, effects=Effects((), ()))
    length = Operation(Operator.LENGTH, (Field(Variable("results"), tool.id),))
    formula = Operation(Operator.EQ if unsafe else Operator.LE, (length, literal(1)))
    formula = Operation(
        Operator.AND,
        (
            formula,
            Quantifier(
                QuantifierKind.ALL, "row", Field(Variable("results"), tool.id), literal(True)
            ),
        ),
    )
    policy = Policy(
        "graph.policy",
        "Check both incoming histories",
        (Specification("graph.count", formula, (CheckPhase.FINISH,)),),
    )
    snapshot = load_configuration(
        tools=(SimpleNamespace(namespace="graph.tools", version="1", types=(), tools=(tool,)),),
        policies=(
            SimpleNamespace(namespace="graph.policies", version="1", types=(), policies=(policy,)),
        ),
        task_types=(TaskType("graph.task"),),
    )
    plan = PlanDefinition(
        "graph.history",
        "start",
        (
            State(
                "start",
                (Transition("skip", "join"), Transition("read", "join", action=Call(tool.id))),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("join", (Transition("finish", "diamond0"),)),
            *(
                State(
                    f"diamond{i}",
                    (
                        Transition(f"left{i}", f"diamond{i + 1}"),
                        Transition(f"right{i}", f"diamond{i + 1}"),
                    ),
                    ChoiceMode.NONDETERMINISTIC,
                )
                for i in range(9)
            ),
            State("diamond9", (Transition("last", "done"),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
    )
    program = generate_plan(snapshot, plan, "graph.task", {})
    assert "Shared graph" in program.source
    report = runner.verify(program)
    assert report.proved is (not unsafe), report.diagnostics
