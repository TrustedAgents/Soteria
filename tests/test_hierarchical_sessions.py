import os
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_subplan_compilation import CHILD, ROOT, TOOL

from soteria import Soteria, TaskType
from soteria.adapters.execution import CallableExecutor
from soteria.language.compilation import compile_plan
from soteria.language.expressions import literal
from soteria.language.plans import PlanContract
from soteria.runtime.events import CallRequest
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.service import AdmissionError


def engine(child=CHILD, runner=None, modular=False):
    # These tests check proofs of inlined bodies; compositional proofs, the
    # default, are covered in test_modular_summaries.py.
    return Soteria(
        tools=(SimpleNamespace(namespace="app.tools", version="1", types=(), tools=(TOOL,)),),
        plans=(SimpleNamespace(namespace="app.plans", version="1", types=(), plans=(child,)),),
        task_types=(TaskType("app.task"),),
        executor=CallableExecutor((TOOL,), {TOOL.id: lambda: 7}),
        dafny=runner,
        modular_verification=modular,
    )


def test_unverified_hierarchy_uses_the_compiler_without_premarking_previous_calls():
    instance = engine()
    session = instance.start_session("app.task")
    session.install_unverified_plan(ROOT, {})
    assert session.plan == ROOT
    instance.execute(session, CallRequest("one", TOOL.id, {}))
    assert not session.before_finish().allowed
    session.install_unverified_plan(ROOT, {})
    instance.execute(session, CallRequest("two", TOOL.id, {}))
    assert not session.before_finish().allowed
    instance.execute(session, CallRequest("three", TOOL.id, {}))
    assert session.before_finish().allowed
    assert len(session.history) == 3


def test_compilation_and_origins_are_deterministic():
    tools, plans = {TOOL.id: TOOL}, {CHILD.id: CHILD}
    first = compile_plan(ROOT, tools, plans)
    second = compile_plan(replace(ROOT, states=tuple(reversed(ROOT.states))), tools, plans)
    assert first.plan == second.plan and first.source_map == second.source_map
    assert len([scope for scope in first.source_map["scopes"] if scope["invocation"]]) == 2


def test_hierarchical_proof_checks_bodies_and_admits_the_same_compiled_semantics():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    runner = DafnyRunner(executable)
    instance = engine(runner=runner)
    session = instance.start_session("app.task")
    artifact = session.verify(ROOT)
    assert artifact.report.proved, artifact.report.diagnostics
    session.install_plan(artifact)
    source_map = artifact.report.program.source_map
    for name, value in session.compilation.source_map.items():
        assert source_map[name] == value
    for obligation in artifact.report.program.obligations:
        for line in obligation.lines:
            assert source_map["assertions"][str(line)] in source_map["states"]
    for identifier in ("one", "two"):
        instance.execute(session, CallRequest(identifier, TOOL.id, {}))
    assert session.before_finish().allowed and session.proof_applicable
    bad = engine(replace(CHILD, contract=PlanContract(ensures=literal(False))), runner)
    failed_session = bad.start_session("app.task")
    rejected = failed_session.verify(ROOT)
    assert not rejected.report.proved
    with pytest.raises(AdmissionError):
        failed_session.install_plan(rejected)
    assert (
        rejected.report.program.premises["configuration"]
        != artifact.report.program.premises["configuration"]
    )
