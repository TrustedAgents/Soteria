"""Unknown Boolean inputs cannot contribute an origin discarded by guidance."""

from types import SimpleNamespace

import pytest
from test_dafny_lineage import runner as runner_fixture

from soteria import (
    ArgumentSource,
    Effects,
    Policy,
    Specification,
    TaskType,
    ToolContract,
    ToolDefinition,
    load_configuration,
)
from soteria.authoring import (
    Binding,
    Call,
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
from soteria.guidance.rendering import apply_guidance
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.session import Session
from soteria.verification.service import VerificationService


@pytest.fixture
def runner():
    return runner_fixture.__wrapped__()


@pytest.mark.parametrize("require_stale_source", (False, True))
def test_dynamic_boolean_witness_keeps_only_usable_origin(runner, require_stale_source):
    stale = ToolDefinition(
        "witness.stale", RecordType(), Primitive.BOOL, effects=Effects(("r",), ())
    )
    fresh = ToolDefinition(
        "witness.fresh",
        RecordType(),
        Primitive.BOOL,
        ToolContract(ensures=Variable("result")),
        Effects(("other",), ()),
    )
    write = ToolDefinition(
        "witness.write", RecordType(), Primitive.UNIT, effects=Effects((), ("r",))
    )
    send = ToolDefinition(
        "witness.send",
        RecordType((("flag", Primitive.BOOL),)),
        Primitive.UNIT,
        effects=Effects((), ()),
    )
    requirement = ArgumentSource(
        send.id, ("flag",), stale.id if require_stale_source else fresh.id, (), (Operator.OR,)
    )
    spec = Specification("witness.origin", literal(True), argument_sources=(requirement,))
    snapshot = load_configuration(
        tools=(
            SimpleNamespace(
                namespace="witness.tools", version="1", types=(), tools=(stale, fresh, write, send)
            ),
        ),
        policies=(
            SimpleNamespace(
                namespace="witness.rules",
                version="1",
                types=(),
                policies=(Policy("witness.policy", "Use the requested real source", (spec,)),),
            ),
        ),
        task_types=(TaskType("witness.task"),),
    )
    plan = PlanDefinition(
        "witness.plan",
        "stale",
        (
            State("stale", (Transition("read_stale", "fresh", action=Call(stale.id, bind="x")),)),
            State("fresh", (Transition("read_fresh", "write", action=Call(fresh.id, bind="y")),)),
            State("write", (Transition("write", "send", action=Call(write.id)),)),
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
                                    "flag", Operation(Operator.OR, (Variable("x"), Variable("y")))
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.BOOL), ("y", Primitive.BOOL))),
    )
    run = Session(snapshot, "witness.task", verification=VerificationService(snapshot, runner))
    artifact = run.verify(plan)
    assert artifact.report.proved is not require_stale_source, artifact.report.diagnostics
    if artifact.report.proved:
        run.install_plan(artifact)
    else:
        run.install_unverified_plan(plan, {})
    for name, result in (("stale", False), ("fresh", True), ("write", None)):
        ticket = run.before_call(CallRequest(name, f"witness.{name}", {})).ticket
        assert ticket is not None
        run.after_call(ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))
    guidance = run.guidance()
    action = apply_guidance(None, guidance)["actions"][0]
    request = run.action_request(action["id"], "send", guidance.cursor)
    assert {reference.call_id for _, reference in request.derivation.sources} == {"fresh"}
    authorization = run.before_call(request)
    assert authorization.allowed is not require_stale_source
    if authorization.allowed:
        run.after_call(authorization.ticket, ToolOutcome(OutcomeStatus.SUCCESS))
        assert run.before_finish().allowed and run.proof_applicable
