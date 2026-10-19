import os
import shutil
from types import SimpleNamespace

import pytest

from soteria import (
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
    Call,
    ChoiceMode,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.verification.dafny.expressions import TranslationError
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.reports import ProofStatus

SAFE = ToolDefinition("app.safe", RecordType(), Primitive.INT)
UNSAFE = ToolDefinition(
    "app.unsafe", RecordType(), Primitive.INT, ToolContract(requires=literal(False))
)
TASK = TaskType("app.task")


def snapshot(policies=(), tools=(SAFE, UNSAFE)):
    return load_configuration(
        tools=[SimpleNamespace(namespace="app.tools", version="1", types=(), tools=tools)],
        policies=[
            SimpleNamespace(namespace="app.policies", version="1", types=(), policies=policies)
        ],
        task_types=[TASK],
    )


def plan(transitions=(), mode=ChoiceMode.ORDERED):
    states = (State("done", terminal=Terminal.ACCEPT),)
    if transitions:
        states = (State("start", transitions, mode),) + states
    return PlanDefinition("app.plan", states[0].id, states)


@pytest.fixture
def runner():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    return DafnyRunner(executable)


def test_safe_overlapping_choices_are_universal(runner):
    value = plan(
        (
            Transition("a", "done", action=Call(SAFE.id)),
            Transition("b", "done", action=Call(SAFE.id)),
        ),
        ChoiceMode.NONDETERMINISTIC,
    )
    policy = Policy(
        "app.branch_logs",
        "Each branch uses its own complete log",
        (
            Specification(
                "app.branch_logs.spec",
                Quantifier(
                    QuantifierKind.ALL, "row", Field(Variable("attempts"), SAFE.id), literal(True)
                ),
            ),
        ),
    )
    program = generate_plan(snapshot((policy,)), value, TASK.id, {})
    report = runner.verify(program)
    assert report.proved, report.diagnostics
    assert program.assumptions[0].subject == SAFE.id
    for obligation in program.obligations:
        for line in obligation.lines:
            assert program.source.splitlines()[line - 1].strip().startswith("assert ")


def test_one_unsafe_enabled_choice_prevents_full_proof_even_without_policies(runner):
    value = plan(
        (
            Transition("safe", "done", action=Call(SAFE.id)),
            Transition("unsafe", "done", action=Call(UNSAFE.id)),
        ),
        ChoiceMode.NONDETERMINISTIC,
    )
    report = runner.verify(generate_plan(snapshot(), value, TASK.id, {}))
    assert not report.proved
    assert all(item.status == ProofStatus.UNKNOWN for item in report.results)


def test_ordered_guards_do_not_evaluate_unreachable_invalid_guard(runner):
    bad = Operation(
        Operator.EQ,
        (
            Operation(Operator.AT, (literal((), SequenceType(Primitive.INT)), literal(0))),
            literal(0),
        ),
    )
    value = plan((Transition("first", "done"), Transition("unreachable", "done", bad)))
    report = runner.verify(generate_plan(snapshot(), value, TASK.id, {}))
    assert report.proved, report.diagnostics


def test_missing_tool_does_not_drop_an_existential_finish_requirement(runner):
    formula = Quantifier(
        QuantifierKind.ANY, "row", Field(Variable("results"), SAFE.id), literal(True)
    )
    policy = Policy(
        "app.required",
        "A safe call must succeed",
        (Specification("app.required.spec", formula, (CheckPhase.FINISH,)),),
    )
    program = generate_plan(snapshot((policy,)), plan(), TASK.id, {})
    assert any(item.subject == "app.required.spec" and item.lines for item in program.obligations)
    report = runner.verify(program)
    assert not report.proved
    assert report.results[0].status == ProofStatus.UNKNOWN


def test_failed_call_prefix_is_checked_before_halting(runner):
    attempts = Operation(Operator.LENGTH, (Field(Variable("attempts"), SAFE.id),))
    results = Operation(Operator.LENGTH, (Field(Variable("results"), SAFE.id),))
    policy = Policy(
        "app.no_failure",
        "Every attempted call must return a result immediately",
        (
            Specification(
                "app.no_failure.spec",
                Operation(Operator.EQ, (attempts, results)),
                (CheckPhase.AFTER_CALL,),
            ),
        ),
    )
    value = plan((Transition("call", "done", action=Call(SAFE.id)),))
    report = runner.verify(generate_plan(snapshot((policy,)), value, TASK.id, {}))
    assert not report.proved
    assert report.results[0].status == ProofStatus.UNKNOWN


def test_nonblocking_requires_an_enabled_transition_for_every_valuation(runner):
    value = plan((Transition("never", "done", literal(False)),))
    report = runner.verify(generate_plan(snapshot(), value, TASK.id, {}))
    assert not report.proved
    assert any(item.obligation.kind == "nonblocking" for item in report.results)


@pytest.mark.parametrize("cover_all", [False, True])
def test_one_satisfiable_guard_is_not_sufficient_for_nonblocking(runner, cover_all):
    routes = (Transition("positive", "done", Operation(Operator.GT, (Variable("x"), literal(0)))),)
    if cover_all:
        routes += (
            Transition("other", "done", Operation(Operator.LE, (Variable("x"), literal(0)))),
        )
    value = PlanDefinition(
        "app.coverage",
        "start",
        (
            State("start", (Transition("read", "choice", action=Call(SAFE.id, bind="x")),)),
            State("choice", routes, ChoiceMode.NONDETERMINISTIC),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.INT),)),
    )
    report = runner.verify(generate_plan(snapshot(), value, TASK.id, {}))
    assert report.proved is cover_all, report.diagnostics


def test_tool_result_assumptions_support_typed_plan_postconditions(runner):
    equals_seven = Operation(Operator.EQ, (Variable("result"), literal(7)))
    tool = ToolDefinition(
        "app.seven", RecordType(), Primitive.INT, ToolContract(ensures=equals_seven)
    )
    value = PlanDefinition(
        "app.seven_plan",
        "start",
        (
            State("start", (Transition("call", "done", action=Call(tool.id, bind="value")),)),
            State("done", terminal=Terminal.ACCEPT, output=Variable("value")),
        ),
        variables=RecordType((("value", Primitive.INT),)),
        result=Primitive.INT,
        contract=PlanContract(ensures=equals_seven),
    )
    report = runner.verify(generate_plan(snapshot(tools=(tool,)), value, TASK.id, {}))
    assert report.proved, report.diagnostics


def test_unformalized_policy_remains_explicit_and_expansion_limit_never_verifies_a_prefix():
    policy = Policy("app.human", "Keep an unformalized rule visible", ())
    program = generate_plan(snapshot((policy,)), plan(), TASK.id, {})
    assert program.obligations[0].unsupported
    value = plan((Transition("route", "done"),))
    with pytest.raises(TranslationError, match="limit"):
        generate_plan(snapshot(), value, TASK.id, {}, expansion_limit=1)
