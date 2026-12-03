from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_evidence_resolution import EVENT, READ, WRITE
from test_execution import PLAN

from soteria import (
    ArgumentSource,
    CheckPhase,
    ConfigurationError,
    Policy,
    Specification,
    TaskType,
    load_configuration,
)
from soteria.authoring import Field, Operation, Operator, Record, Variable, literal
from soteria.language.types import Primitive, RecordType
from soteria.language.values import freeze
from soteria.runtime.checks import CheckStatus, check_policies
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.provenance import EvidenceExpression, ResultReference
from soteria.verification.dafny.plans import generate_plan, policy_placements

SEND = replace(WRITE, id="app.send", parameters=RecordType((("count", Primitive.INT),)))
SOURCE = ArgumentSource(SEND.id, ("count",), READ.id, ("count",))
SPEC = Specification("app.origin", literal(True), argument_sources=(SOURCE,))


def snapshot(spec=SPEC):
    return load_configuration(
        tools=(
            SimpleNamespace(
                namespace="app.tools", version="1", types=(), tools=(READ, WRITE, SEND)
            ),
        ),
        policies=(
            SimpleNamespace(
                namespace="app.rules",
                version="1",
                types=(),
                policies=(Policy("app.policy", "Use the observed count", (spec,)),),
            ),
        ),
        task_types=(TaskType("app.task"),),
    )


def request(expr=None):
    expr = Field(Variable("read"), "count") if expr is None else expr
    return CallRequest(
        "send",
        SEND.id,
        {"count": 7},
        derivation=EvidenceExpression(
            Record((("count", expr),)), (("read", ResultReference("read")),)
        ),
    )


def check(req, spec=SPEC, events=(EVENT,)):
    return check_policies(
        snapshot(spec), "app.task", freeze({}), events, CheckPhase.BEFORE_CALL, pending=req
    )[0]


def test_equal_literal_does_not_satisfy_derivation_and_absent_metadata_is_uncheckable():
    assert check(request()).status == CheckStatus.SATISFIED
    assert check(CallRequest("send", SEND.id, {"count": 7})).status == CheckStatus.UNCHECKABLE
    constant = EvidenceExpression.from_value({"count": 7}, SEND.parameters)
    assert (
        check(CallRequest("send", SEND.id, {"count": 7}, derivation=constant)).status
        == CheckStatus.VIOLATED
    )


def test_an_unrelated_field_cannot_launder_a_literal_argument():
    target = replace(
        SEND, parameters=RecordType((("count", Primitive.INT), ("other", Primitive.INT)))
    )
    # Inspecting a sibling source expression must not certify the selected literal.
    from soteria.runtime.lineage import argument_origins

    recipe = EvidenceExpression(
        Record((("count", literal(7)), ("other", Field(Variable("read"), "count")))),
        (("read", ResultReference("read")),),
    )
    assert argument_origins(recipe, ("count",)) == ()
    assert argument_origins(recipe, ("other",))[0].source.path == ("count",)
    assert target.parameters != SEND.parameters


def test_only_explicitly_allowed_transformations_satisfy_required_origin():
    req = request(Operation(Operator.ADD, (Field(Variable("read"), "count"), literal(0))))
    assert check(req).status == CheckStatus.VIOLATED
    allowed = replace(SPEC, argument_sources=(replace(SOURCE, transformations=(Operator.ADD,)),))
    assert check(req, allowed).status == CheckStatus.SATISFIED


def test_historical_check_uses_original_call_time_and_preserves_prior_failure():
    sent = CallEvent(2, request(), ToolOutcome(OutcomeStatus.SUCCESS))
    write = CallEvent(3, CallRequest("write", WRITE.id, {}), ToolOutcome(OutcomeStatus.SUCCESS))
    checks = check_policies(
        snapshot(), "app.task", freeze({}), (EVENT, sent, write), CheckPhase.FINISH
    )
    assert checks[0].status == CheckStatus.SATISFIED
    stale = replace(write, index=2)
    assert check(request(), events=(EVENT, stale)).status == CheckStatus.UNCHECKABLE


def test_requirement_changes_fingerprint_and_rejects_unknown_tools_or_bad_paths():
    assert snapshot().fingerprint != snapshot(replace(SPEC, argument_sources=())).fingerprint
    for source in (
        replace(SOURCE, source_tool="app.absent"),
        replace(SOURCE, result_path=("absent",)),
    ):
        with pytest.raises(ConfigurationError):
            snapshot(replace(SPEC, argument_sources=(source,)))


def test_dafny_manifest_includes_every_supported_lineage_phase():
    program = generate_plan(snapshot(), PLAN, "app.task", {}, {}, ())
    obligations = [item for item in program.obligations if item.subject == SPEC.id]
    assert [item.phase for item in obligations] == list(policy_placements(SPEC))
    assert all(not item.unsupported for item in obligations)
