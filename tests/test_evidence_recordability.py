import sys

import pytest
from test_session import READ, session

from soteria.authoring import Operation, Operator, Primitive, Record, literal
from soteria.language.values import UnsupportedValue, freeze_evidence
from soteria.runtime.checkpoints import SessionCheckpoint
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.provenance import EvidenceExpression


def test_integer_serialization_limit_cannot_strand_an_executed_call():
    original = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(640)
        run = session()
        ticket = run.before_call(CallRequest("read", READ.id, {})).ticket
        outcome = ToolOutcome(OutcomeStatus.SUCCESS, 10**700)
        assert outcome.status == OutcomeStatus.INVALID
        feedback = run.after_call(ticket, outcome)
        assert feedback.event.outcome.status == OutcomeStatus.INVALID
        assert len(run.history) == 1 and not run.before_finish().allowed
        assert not any(check.id == "session.pending" for check in run.before_finish().checks)
        assert SessionCheckpoint.from_json(run.checkpoint().to_json()) == run.checkpoint()
        assert run.after_call(ticket, outcome) is feedback
        with pytest.raises(UnsupportedValue, match="serialized"):
            CallRequest("before", READ.id, {"number": 10**700})
        with pytest.raises(UnsupportedValue, match="serialized"):
            DecisionBinding("decision", "app.choice", {}, 10**700)
    finally:
        sys.set_int_max_str_digits(original)


def test_depth_limit_also_applies_to_incrementally_built_frozen_payloads():
    value = 1
    for _ in range(129):
        value = (value,)
    with pytest.raises(UnsupportedValue, match="depth"):
        freeze_evidence(value)
    outcome = ToolOutcome(OutcomeStatus.SUCCESS, value)
    assert outcome.status == OutcomeStatus.INVALID


def test_small_argument_cannot_hide_unrecordable_intermediate_derivation():
    original = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(640)
        huge = literal(10**700, Primitive.INT)
        recipe = EvidenceExpression(Record((("number", Operation(Operator.SUB, (huge, huge))),)))
        # The computed argument is small, but recording its claimed construction
        # would fail. Reject before a ticket or external effect can exist.
        with pytest.raises(UnsupportedValue, match="serialized"):
            CallRequest("before", READ.id, {"number": 0}, derivation=recipe)
    finally:
        sys.set_int_max_str_digits(original)
