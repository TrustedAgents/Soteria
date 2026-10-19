import os
import shutil

import pytest

from examples.batch_audit.application import make_engine
from examples.batch_audit.plans import BATCH_PLAN
from examples.batch_audit.task import TASK
from examples.batch_audit.tools import INSPECT
from soteria import Alignment, CallRequest
from soteria.authoring import PlanDefinition, State, Terminal
from soteria.verification.dafny.runner import DafnyRunner

ITEM = {"id": "duplicate", "text": "Review this document"}
CONTEXT = {"items": (ITEM, ITEM)}


def inspect(instance, run, identifier, occurrence, alignment=Alignment.AUTO):
    return instance.execute(
        run,
        CallRequest(identifier, INSPECT.id, {"item": ITEM, "occurrence": occurrence}, alignment),
    )


def test_repeated_values_do_not_erase_occurrences_or_required_inspections():
    instance, inspections = make_engine()
    run = instance.start_session(TASK.id, CONTEXT)
    run.install_unverified_plan(BATCH_PLAN, CONTEXT)
    inspect(instance, run, "first", 0)
    assert not run.before_finish().allowed
    inspect(instance, run, "second", 1)
    assert run.before_finish().allowed
    assert inspections == [(0, "duplicate"), (1, "duplicate")]
    assert run.before_finish().witness.output == (True, True)


def test_duplicate_results_and_plan_replacement_cannot_bypass_completion_policy():
    instance, _ = make_engine()
    run = instance.start_session(TASK.id, CONTEXT)
    run.install_unverified_plan(BATCH_PLAN, CONTEXT)
    inspect(instance, run, "first", 0)
    inspect(instance, run, "duplicate", 0, Alignment.OFF_PLAN)
    run.install_unverified_plan(
        PlanDefinition("audit.claim", "done", (State("done", terminal=Terminal.ACCEPT),)), {}
    )
    completion = run.before_finish()
    assert completion.plan_accepted and not completion.policies_satisfied
    assert any(check.id == "audit.complete.spec" and check.blocks for check in completion.checks)


def test_invalid_scope_is_blocked_and_disapproval_halts_without_returning_a_prefix():
    instance, inspections = make_engine(rejected=(1,))
    run = instance.start_session(TASK.id, CONTEXT)
    run.install_unverified_plan(BATCH_PLAN, CONTEXT)
    assert not inspect(instance, run, "outside", 2).dispatched
    assert not inspections and not run.history
    inspect(instance, run, "first", 0)
    inspect(instance, run, "second", 1)
    assert not run.before_finish().allowed
    assert not run.before_finish().plan_accepted


def test_parsed_application_verifies_and_replays_without_more_tool_executions():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    instance, inspections = make_engine(dafny=DafnyRunner(executable))
    run = instance.start_session(TASK.id, CONTEXT)
    artifact = run.verify(BATCH_PLAN, CONTEXT)
    assert artifact.report.proved, artifact.report.diagnostics
    run.install_plan(artifact, CONTEXT)
    inspect(instance, run, "first", 0)
    restored = instance.restore_session(run.checkpoint(), task_type=TASK.id)
    assert len(inspections) == 1 and restored.frontier == run.frontier
    inspect(instance, restored, "second", 1)
    assert restored.proof_applicable and restored.before_finish().allowed
