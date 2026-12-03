import os
import shutil
from types import SimpleNamespace

import pytest
from test_iteration_compilation import CALL_BODY, TOOL
from test_iteration_validation import batch

from soteria import Soteria, TaskType
from soteria.adapters.execution import CallableExecutor
from soteria.runtime.events import CallRequest
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.service import AdmissionError


def engine(runner=None):
    return Soteria(
        tools=(SimpleNamespace(namespace="batch.tools", version="1", types=(), tools=(TOOL,)),),
        plans=(
            SimpleNamespace(namespace="batch.plans", version="1", types=(), plans=(CALL_BODY,)),
        ),
        task_types=(TaskType("batch.task"),),
        executor=CallableExecutor((TOOL,), {TOOL.id: lambda value: value}),
        dafny=runner,
        # The proof's scopes are compared with the inlined runtime compilation.
        modular_verification=False,
    )


def test_iteration_admission_checks_the_exact_bound_and_uses_shared_runtime_semantics():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    instance = engine(DafnyRunner(executable))
    session = instance.start_session("batch.task")
    plan = batch(max_items=2)
    artifact = session.verify(plan, {"values": (7, 7)})
    assert artifact.report.proved, artifact.report.diagnostics
    session.install_plan(artifact, {"values": (7, 7)})
    assert artifact.report.program.source_map["scopes"] == session.compilation.source_map["scopes"]
    instance.execute(session, CallRequest("one", TOOL.id, {"value": 7}))
    assert not session.before_finish().allowed
    instance.execute(session, CallRequest("two", TOOL.id, {"value": 7}))
    completion = session.before_finish()
    assert completion.allowed and completion.witness.output == (7, 7)
    assert session.proof_applicable
    oversized = instance.start_session("batch.task")
    rejected = oversized.verify(plan, {"values": (7, 7, 7)})
    assert not rejected.report.proved
    with pytest.raises(AdmissionError):
        oversized.install_plan(rejected, {"values": (7, 7, 7)})
    oversized.install_unverified_plan(plan, {"values": (7, 7, 7)})
    assert "iteration_bound failed" in oversized.before_finish().path_issues[0]
    assert not oversized.history
