from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_tracker import tracker as tracker_fixture

from soteria import (
    Alignment,
    CallRequest,
    Effects,
    EvidenceExpression,
    HistoricalBinding,
    HistoricalValidity,
    OutcomeStatus,
    Primitive,
    RecordType,
    Session,
    SessionError,
    TaskType,
    ToolDefinition,
    ToolOutcome,
    configuration_id,
    load_configuration,
)
from soteria.runtime.replay import replay_session

RECEIPT = ToolDefinition(
    "sample.historical",
    RecordType(),
    RecordType((("as_of", Primitive.INT), ("id", Primitive.INT))),
    effects=Effects(("archive",), ()),
)


class ArchiveChecker:
    namespace = "sample.archive"
    version = "1"

    def validate(self, claim, target, evidence, *, snapshot, history):
        # Application-owned trust rule: this tool queries an authoritative versioned
        # archive. A current lookup or a model assertion cannot attest a past value.
        if claim.variable != "id" or len(claim.derivation.sources) != 1:
            return None
        reference = claim.derivation.sources[0][1]
        source = next(item for item in history if item.request.id == reference.call_id)
        if source.request.tool != RECEIPT.id or reference.path != ("id",):
            return None
        if source.outcome.result["as_of"] != target.after_call_index:
            return None
        if evidence.value != source.outcome.result["id"]:
            return None
        return HistoricalValidity(("contacts",))


def call(run, tool, result=None, args=None, alignment=Alignment.AUTO):
    req = CallRequest(f"call-{len(run.history) + 1}", tool, args or {}, alignment)
    auth = run.before_call(req)
    assert auth.allowed, auth.checks
    return run.after_call(auth.ticket, ToolOutcome(OutcomeStatus.SUCCESS, result))


def setup(checker=ArchiveChecker()):
    machine = tracker_fixture.__wrapped__().machine
    tools = (*machine.tools.values(), RECEIPT)
    snapshot = load_configuration(
        tools=(SimpleNamespace(namespace="sample.tools", version="1", types=(), tools=tools),),
        task_types=(TaskType("sample.task"),),
    )
    run = Session(snapshot, "sample.task", historical_checker=checker)
    run.install_unverified_plan(machine.plan, {})
    call(run, "sample.lookup", 7)
    call(run, "sample.write")
    configs = run.frontier.configurations
    call(run, "sample.email", args={"id": 7})
    call(run, RECEIPT.id, {"as_of": 2, "id": 7}, alignment=Alignment.OFF_PLAN)
    claims = tuple(
        HistoricalBinding(
            f"fact{i}",
            3,
            configuration_id(config),
            "id",
            EvidenceExpression.from_result("call-4", ("id",)),
        )
        for i, config in enumerate(configs)
    )
    return run, claims


def test_later_historical_receipt_resolves_original_alignment_and_replays():
    run, claims = setup()
    history = run.history
    assert not run.before_finish().allowed
    feedback = run.reconcile_history(claims)
    assert feedback.accepted, feedback.checks
    assert run.before_finish().allowed and run.history == history
    assert not run.proof_applicable
    checkpoint = run.checkpoint()
    assert run.reconcile_history(claims).accepted  # Duplicate delivery is a no-op.
    assert run.checkpoint() == checkpoint
    restored = replay_session(
        run.snapshot, checkpoint, task_type="sample.task", historical_checker=ArchiveChecker()
    )
    assert restored.frontier == run.frontier and restored.history == history
    assert restored.before_finish().allowed
    with pytest.raises(SessionError, match="checker identity"):
        replay_session(run.snapshot, checkpoint, task_type="sample.task")


def test_current_equal_lookup_and_missing_checker_cannot_establish_past_fact():
    run, claims = setup()
    before = run.checkpoint()
    current = replace(claims[0], derivation=EvidenceExpression.from_result("call-1"))
    assert not run.reconcile_history((current,)).accepted
    assert run.checkpoint() == before
    missing, claims = setup(None)
    result = missing.reconcile_history(claims)
    assert not result.accepted and "No host" in result.checks[0].message
    assert not missing.before_finish().allowed


def test_wrong_historical_time_and_checker_errors_leave_state_unchanged():
    run, claims = setup()
    before = run.checkpoint()
    assert not run.reconcile_history((replace(claims[0], before_progress=4),)).accepted
    assert run.checkpoint() == before

    class Broken(ArchiveChecker):
        def validate(self, *args, **kwargs):
            raise RuntimeError("archive unavailable")

    run, claims = setup(Broken())
    before = run.checkpoint()
    result = run.reconcile_history(claims)
    assert not result.accepted and "archive unavailable" in result.checks[0].message
    assert run.checkpoint() == before


def test_replay_revalidates_the_receipt_instead_of_trusting_saved_success():
    run, claims = setup()
    assert run.reconcile_history(claims).accepted

    class Rejected(ArchiveChecker):
        def validate(self, *args, **kwargs):
            return None

    with pytest.raises(SessionError, match="no longer valid"):
        replay_session(
            run.snapshot, run.checkpoint(), task_type="sample.task", historical_checker=Rejected()
        )
