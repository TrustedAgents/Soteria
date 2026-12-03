"""Static origin proofs agree with the checked runtime derivation boundary."""

import os
import shutil
from types import SimpleNamespace

import pytest

from soteria import (
    ArgumentSource,
    Effects,
    Policy,
    Specification,
    TaskType,
    ToolDefinition,
    load_configuration,
)
from soteria.language.expressions import Field, Operation, Operator, Variable, literal
from soteria.language.plans import Binding, Call, PlanDefinition, State, Terminal, Transition
from soteria.language.types import Primitive, RecordType
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.provenance import EvidenceExpression, ResultReference
from soteria.runtime.session import Session
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.service import VerificationService


@pytest.fixture
def runner():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    return DafnyRunner(executable)


def scenario(kind="copy", *, allow_add=False):
    result = RecordType((("count", Primitive.INT), ("other", Primitive.INT)))
    read = ToolDefinition("origin.read", RecordType(), result, effects=Effects(("resource",), ()))
    send = ToolDefinition(
        "origin.send",
        RecordType((("count", Primitive.INT),)),
        Primitive.UNIT,
        effects=Effects((), ()),
    )
    source = ArgumentSource(
        send.id,
        ("count",),
        read.id,
        ("count",),
        transformations=(Operator.ADD,) if allow_add else (),
    )
    spec = Specification("origin.required", literal(True), argument_sources=(source,))
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(namespace="origin.tools", version="1", types=(), tools=(read, send)),
        ),
        policies=(
            SimpleNamespace(
                namespace="origin.policies",
                version="1",
                types=(),
                policies=(Policy("origin.policy", "Use the observed count", (spec,)),),
            ),
        ),
        task_types=(TaskType("origin.task"),),
    )
    expr = (
        literal(7)
        if kind == "literal"
        else Field(Variable("observation"), "other" if kind == "wrong_field" else "count")
    )
    if kind == "transformed":
        expr = Operation(Operator.ADD, (expr, literal(0)))
    plan = PlanDefinition(
        "origin.plan",
        "read",
        (
            State(
                "read", (Transition("read_call", "copy", action=Call(read.id, bind="observation")),)
            ),
            State("copy", (Transition("copy_value", "send", updates=(Binding("count", expr),)),)),
            State(
                "send",
                (
                    Transition(
                        "send_call",
                        "done",
                        action=Call(send.id, (Binding("count", Variable("count")),)),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("observation", result), ("count", Primitive.INT))),
    )
    return snapshot, plan


@pytest.mark.parametrize(
    "kind,allowed,proved",
    [
        ("copy", False, True),
        ("literal", False, False),
        ("wrong_field", False, False),
        ("transformed", False, False),
        ("transformed", True, True),
    ],
)
def test_exact_copied_and_transformed_origins(runner, kind, allowed, proved):
    snapshot, plan = scenario(kind, allow_add=allowed)
    session = Session(snapshot, "origin.task", verification=VerificationService(snapshot, runner))
    artifact = session.verify(plan)
    assert artifact.report.proved is proved, artifact.report.diagnostics
    assert not any(item.unsupported for item in artifact.report.program.obligations)
    if proved:
        session.install_plan(artifact)
    else:
        session.install_unverified_plan(plan, {})
    auth = session.before_call(CallRequest("read", "origin.read", {}))
    assert auth.allowed
    session.after_call(auth.ticket, ToolOutcome(OutcomeStatus.SUCCESS, {"count": 7, "other": 7}))
    from soteria.language.expressions import Record

    expr = (
        literal(7)
        if kind == "literal"
        else Field(Variable("read"), "other" if kind == "wrong_field" else "count")
    )
    if kind == "transformed":
        expr = Operation(Operator.ADD, (expr, literal(0)))
    recipe = EvidenceExpression(
        Record((("count", expr),)),
        () if kind == "literal" else (("read", ResultReference("read")),),
    )
    auth = session.before_call(CallRequest("send", "origin.send", {"count": 7}, derivation=recipe))
    assert auth.allowed is proved
    if proved:
        session.after_call(auth.ticket, ToolOutcome(OutcomeStatus.SUCCESS, None))
        assert session.before_finish().allowed


@pytest.mark.parametrize("kind", ["constructed", "dynamic", "quantified"])
def test_unsupported_lineage_remains_explicit(runner, kind):
    from dataclasses import replace

    from soteria.language.expressions import Quantifier, QuantifierKind
    from soteria.verification.reports import ProofStatus

    snapshot, plan = scenario()
    count = Field(Variable("observation"), "count")
    source = Operation(Operator.SINGLETON, (count,))
    if kind == "quantified":
        expression = Quantifier(QuantifierKind.COUNT, "item", source, literal(True))
    else:
        index = Operation(Operator.SUB, (count, count)) if kind == "dynamic" else literal(0)
        expression = Operation(Operator.AT, (source, index))
    states = list(plan.states)
    states[1] = State(
        "copy", (Transition("copy_value", "send", updates=(Binding("count", expression),)),)
    )
    plan = replace(plan, states=tuple(states))
    session = Session(snapshot, "origin.task", verification=VerificationService(snapshot, runner))
    report = session.verify(plan).report
    assert not report.proved
    obligations = [item for item in report.results if item.obligation.subject == "origin.required"]
    # A prefix-closed formula is one obligation, checked at terminal states.
    assert [item.obligation.phase for item in obligations] == ["terminal"]
    assert all(item.status == ProofStatus.UNSUPPORTED for item in obligations)


def test_nested_subplan_preserves_field_origin(runner):
    from dataclasses import replace

    from soteria.language.plans import Invoke

    snapshot, plan = scenario()
    read = next(tool for tool in snapshot.tools if tool.id == "origin.read")
    child = PlanDefinition(
        "origin.child",
        "read",
        (
            State("read", (Transition("read_call", "done", action=Call(read.id, bind="value")),)),
            State("done", terminal=Terminal.ACCEPT, output=Field(Variable("value"), "count")),
        ),
        variables=RecordType((("value", read.result),)),
        result=Primitive.INT,
    )
    # Snapshot fingerprints include full child content, not just its version.
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(namespace="origin.tools", version="1", types=(), tools=snapshot.tools),
        ),
        policies=(
            SimpleNamespace(
                namespace="origin.policies", version="1", types=(), policies=snapshot.policies
            ),
        ),
        plans=(SimpleNamespace(namespace="origin.plans", version="1", types=(), plans=(child,)),),
        task_types=snapshot.task_types,
    )
    plan = replace(
        plan,
        entry="child",
        states=(
            State("child", (Transition("invoke", "send", action=Invoke(child.id, bind="count")),)),
            plan.states[2],
            plan.states[3],
        ),
    )
    report = VerificationService(snapshot, runner).verify(plan, "origin.task", {}, {}).report
    assert report.proved, report.diagnostics


@pytest.mark.parametrize("nested", [False, True])
def test_decisive_literal_cannot_claim_discarded_boolean_origin(runner, nested):
    from dataclasses import replace

    snapshot, plan = scenario()
    equal = Operation(Operator.EQ, (Field(Variable("observation"), "count"), literal(7)))
    expression = Operation(Operator.OR, (equal, literal(True)))
    if nested:
        expression = Operation(Operator.OR, (expression, equal))
    tools = tuple(
        replace(tool, parameters=RecordType((("count", Primitive.BOOL),)))
        if tool.id == "origin.send"
        else tool
        for tool in snapshot.tools
    )
    source = ArgumentSource(
        "origin.send", ("count",), "origin.read", ("count",), (Operator.EQ, Operator.OR)
    )
    spec = Specification("origin.required", literal(True), argument_sources=(source,))
    snapshot = load_configuration(
        tools=(SimpleNamespace(namespace="origin.tools", version="1", types=(), tools=tools),),
        policies=(
            SimpleNamespace(
                namespace="origin.policies",
                version="1",
                types=(),
                policies=(Policy("origin.policy", "Use the actual origin", (spec,)),),
            ),
        ),
        task_types=snapshot.task_types,
    )
    states = list(plan.states)
    states[1] = State(
        "copy", (Transition("copy_value", "send", updates=(Binding("count", expression),)),)
    )
    plan = replace(
        plan,
        states=tuple(states),
        variables=RecordType(
            tuple(
                (name, Primitive.BOOL if name == "count" else typ)
                for name, typ in plan.variables.fields
            )
        ),
    )
    report = VerificationService(snapshot, runner).verify(plan, "origin.task", {}, {}).report
    assert not report.proved, report.diagnostics
    assert not any(item.obligation.unsupported for item in report.results)


@pytest.mark.parametrize("kind", ["branch_literal", "opaque_decision", "wrong_tool"])
def test_alternative_or_opaque_values_cannot_invent_origins(runner, kind):
    from dataclasses import replace

    from soteria.language.plans import ChoiceMode, Decide, DecisionSpec

    snapshot, plan = scenario()
    states = list(plan.states)
    copied = Field(Variable("observation"), "count")
    if kind == "branch_literal":
        states[1] = State(
            "copy",
            (
                Transition("copy_value", "send", updates=(Binding("count", copied),)),
                Transition("literal_value", "send", updates=(Binding("count", literal(7)),)),
            ),
            ChoiceMode.NONDETERMINISTIC,
        )
    elif kind == "opaque_decision":
        decision = DecisionSpec(
            "origin.answer", RecordType((("input", Primitive.INT),)), Primitive.INT
        )
        states[1] = State(
            "copy",
            (
                Transition(
                    "decide", "send", action=Decide(decision, (Binding("input", copied),), "count")
                ),
            ),
        )
    else:
        other = replace(snapshot.tools[0], id="origin.other")
        snapshot = load_configuration(
            tools=(
                SimpleNamespace(
                    namespace="origin.tools", version="1", types=(), tools=(*snapshot.tools, other)
                ),
            ),
            policies=(
                SimpleNamespace(
                    namespace="origin.policies", version="1", types=(), policies=snapshot.policies
                ),
            ),
            task_types=snapshot.task_types,
        )
        states[0] = State(
            "read", (Transition("read_call", "copy", action=Call(other.id, bind="observation")),)
        )
    report = (
        VerificationService(snapshot, runner)
        .verify(replace(plan, states=tuple(states)), "origin.task", {}, {})
        .report
    )
    assert not report.proved, report.diagnostics
    assert not any(item.obligation.unsupported for item in report.results)


@pytest.mark.parametrize("valid", [False, True])
def test_finish_only_origin_checks_include_historical_calls(runner, valid):
    from dataclasses import replace

    from soteria import CheckPhase
    from soteria.language.expressions import Record
    from soteria.runtime.events import CallEvent

    snapshot, _ = scenario()
    policy = snapshot.policies[0]
    spec = replace(policy.specifications[0], phases=(CheckPhase.FINISH,))
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(namespace="origin.tools", version="1", types=(), tools=snapshot.tools),
        ),
        policies=(
            SimpleNamespace(
                namespace="origin.policies",
                version="1",
                types=(),
                policies=(replace(policy, specifications=(spec,)),),
            ),
        ),
        task_types=snapshot.task_types,
    )
    recipe = EvidenceExpression(
        Record((("count", Field(Variable("read"), "count") if valid else literal(7)),)),
        (("read", ResultReference("read")),) if valid else (),
    )
    history = (
        CallEvent(
            1,
            CallRequest("read", "origin.read", {}),
            ToolOutcome(OutcomeStatus.SUCCESS, {"count": 7, "other": 7}),
        ),
        CallEvent(
            2,
            CallRequest("send", "origin.send", {"count": 7}, derivation=recipe),
            ToolOutcome(OutcomeStatus.SUCCESS, None),
        ),
    )
    plan = PlanDefinition("origin.finish", "done", (State("done", terminal=Terminal.ACCEPT),))
    report = (
        VerificationService(snapshot, runner).verify(plan, "origin.task", {}, {}, history).report
    )
    assert report.proved is valid, report.diagnostics


@pytest.mark.parametrize("index", [0, 1])
def test_constant_sequence_projection_retains_exact_result_index(runner, index):
    from soteria import ToolContract
    from soteria.language.types import SequenceType

    read = ToolDefinition(
        "indexed.read",
        RecordType(),
        SequenceType(Primitive.INT),
        ToolContract(
            ensures=Operation(
                Operator.GE, (Operation(Operator.LENGTH, (Variable("result"),)), literal(2))
            )
        ),
        Effects((), ()),
    )
    send = ToolDefinition(
        "indexed.send",
        RecordType((("value", Primitive.INT),)),
        Primitive.UNIT,
        effects=Effects((), ()),
    )
    spec = Specification(
        "indexed.source",
        literal(True),
        argument_sources=(ArgumentSource(send.id, ("value",), read.id, (0,)),),
    )
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(namespace="indexed.tools", version="1", types=(), tools=(read, send)),
        ),
        policies=(
            SimpleNamespace(
                namespace="indexed.policies",
                version="1",
                types=(),
                policies=(Policy("indexed.policy", "Use the first result", (spec,)),),
            ),
        ),
        task_types=(TaskType("indexed.task"),),
    )
    plan = PlanDefinition(
        "indexed.plan",
        "read",
        (
            State("read", (Transition("read", "send", action=Call(read.id, bind="items")),)),
            State(
                "send",
                (
                    Transition(
                        "send",
                        "done",
                        action=Call(
                            send.id,
                            (
                                Binding(
                                    "value",
                                    Operation(Operator.AT, (Variable("items"), literal(index))),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("items", read.result),)),
    )
    report = VerificationService(snapshot, runner).verify(plan, "indexed.task", {}, {}).report
    assert report.proved is (index == 0), report.diagnostics
