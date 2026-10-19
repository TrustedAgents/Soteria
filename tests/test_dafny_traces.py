import os
import shutil

import pytest

from soteria.interfaces.tools import ToolDefinition
from soteria.language.types import Primitive, RecordType
from soteria.language.values import freeze
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.trace import trace_bindings
from soteria.verification.dafny.expressions import ExpressionEncoder
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.dafny.traces import TraceEncoder
from soteria.verification.reports import Obligation, VerificationProgram


def test_generated_trace_matches_runtime_with_failures_and_absent_tools():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    tools = {
        name: ToolDefinition(name, RecordType(), Primitive.INT)
        for name in ("app.first", "app.second", "app.absent")
    }
    history = (
        CallEvent(1, CallRequest("a", "app.first", {}), ToolOutcome(OutcomeStatus.SUCCESS, 3)),
        CallEvent(2, CallRequest("b", "app.second", {}), ToolOutcome(OutcomeStatus.FAILED)),
    )
    event = CallEvent(3, CallRequest("c", "app.first", {}), ToolOutcome(OutcomeStatus.SUCCESS, 7))
    encoder = ExpressionEncoder()
    trace = TraceEncoder(encoder, tools, RecordType(), freeze({}), history)
    args = encoder.value(freeze({}), RecordType())
    statements = list(trace.initialization) + list(trace.attempt("app.first", args))
    pending = trace_bindings(tools, freeze({}), history, event.request)
    for name, typ in trace.schema.items():
        statements.append(f"assert {trace.names[name]} == {encoder.value(pending[name], typ)};")
    statements.extend(trace.result("app.first", args, "7"))
    expected = trace_bindings(tools, freeze({}), history + (event,))
    for name, typ in trace.schema.items():
        statements.append(f"assert {trace.names[name]} == {encoder.value(expected[name], typ)};")
    source = (
        encoder.declarations + "\nghost method VerifyPlan() {\n" + "\n".join(statements) + "\n}"
    )
    report = DafnyRunner(executable).verify(
        VerificationProgram(
            source,
            (Obligation("trace", "agreement", "trace"),),
            (),
            {},
        )
    )
    assert report.proved, report.diagnostics
