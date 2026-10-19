from dataclasses import replace

import pytest

from soteria.interfaces.policies import trace_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.types import Primitive, RecordType, conforms
from soteria.language.values import fingerprint, freeze
from soteria.runtime.events import (
    Alignment,
    CallEvent,
    CallRequest,
    OutcomeStatus,
    ToolOutcome,
    event_data,
)
from soteria.runtime.trace import TraceError, trace_bindings

TOOL = ToolDefinition("sample.lookup", RecordType((("id", Primitive.INT),)), Primitive.INT)
TOOLS = {TOOL.id: TOOL}


def request(identifier="call-1"):
    return CallRequest(identifier, TOOL.id, {"id": 7})


def test_request_and_outcome_are_detached_from_host_mutation():
    arguments = {"id": 7}
    result = {"items": [1]}
    req = CallRequest("one", TOOL.id, arguments, Alignment.OFF_PLAN)
    outcome = ToolOutcome(OutcomeStatus.SUCCESS, result)
    arguments["id"] = 8
    result["items"].clear()
    assert req.arguments["id"] == 7
    assert outcome.result["items"] == (1,)


def test_unsupported_result_can_be_reported_without_losing_the_call():
    event = CallEvent(1, request(), ToolOutcome(OutcomeStatus.SUCCESS, object()))
    assert event.outcome.status == OutcomeStatus.INVALID
    assert "Unsupported" in event.outcome.message
    with pytest.raises(TraceError, match="unrepresentable"):
        trace_bindings(TOOLS, freeze({}), (event,))


def test_pending_and_failed_calls_have_attempts_but_no_successful_result():
    failed = CallEvent(1, request(), ToolOutcome(OutcomeStatus.FAILED, message="Unavailable"))
    bindings = trace_bindings(TOOLS, freeze({}), (failed,), request("call-2"))
    assert len(bindings["attempts"][TOOL.id]) == 2
    assert bindings["results"][TOOL.id] == ()
    assert bindings["attempts"][TOOL.id][1]["index"] == 2
    schema = trace_schema(TOOLS, RecordType())
    assert all(conforms(bindings[name], typ) for name, typ in schema.items())


def test_successful_result_is_correlated_to_exact_attempt():
    event = CallEvent(1, request(), ToolOutcome(OutcomeStatus.SUCCESS, 8))
    bindings = trace_bindings(TOOLS, freeze({}), (event,))
    assert bindings["results"][TOOL.id][0] == freeze({"args": {"id": 7}, "index": 1, "result": 8})
    changed = replace(event, outcome=ToolOutcome(OutcomeStatus.SUCCESS, True))
    assert fingerprint(event_data(changed)) != fingerprint(event_data(event))
    with pytest.raises(TraceError, match="invalid schema"):
        trace_bindings(TOOLS, freeze({}), (changed,))


def test_replayed_duplicates_and_missing_indices_are_not_normalized_away():
    event = CallEvent(1, request(), ToolOutcome(OutcomeStatus.UNCERTAIN, message="Timed out"))
    for events in ((event, event), (replace(event, index=2),)):
        with pytest.raises(TraceError, match="contiguous"):
            trace_bindings(TOOLS, freeze({}), events)


def test_all_declared_logs_exist_before_any_call():
    bindings = trace_bindings(TOOLS, freeze({}), ())
    assert bindings["attempts"][TOOL.id] == ()
    assert bindings["results"][TOOL.id] == ()


def test_cyclic_tool_result_becomes_an_explicit_invalid_outcome():
    cycle = []
    cycle.append(cycle)
    outcome = ToolOutcome(OutcomeStatus.SUCCESS, cycle)
    assert outcome.status == OutcomeStatus.INVALID
    assert "Cyclic" in outcome.message
