import os
import shutil
from dataclasses import replace

import pytest
from test_decision_validation import PLAN, SPEC

from soteria import TaskType, load_configuration
from soteria.language.expressions import Operation, Operator, Variable, literal
from soteria.language.plans import PlanContract
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner


def program(condition):
    snapshot = load_configuration(task_types=(TaskType("app.task"),))
    plan = replace(PLAN, contract=PlanContract(ensures=condition))
    return generate_plan(snapshot, plan, "app.task", {})


def test_decisions_have_explicit_assumptions_and_no_fabricated_tool_trace():
    generated = program(Operation(Operator.GE, (Variable("result"), literal(3))))
    assumptions = [item for item in generated.assumptions if item.kind == "decision_contract"]
    assert len(assumptions) == 1 and assumptions[0].subject == SPEC.id
    assert "No derivation" in assumptions[0].description
    assert "decision_precondition" in {item.kind for item in generated.obligations}
    assert "tool_contract" not in {item.kind for item in generated.assumptions}


def test_dafny_quantifies_over_all_validated_decision_outputs():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    runner = DafnyRunner(executable)
    valid = runner.verify(program(Operation(Operator.GE, (Variable("result"), literal(3)))))
    assert valid.proved, valid.diagnostics
    stronger = runner.verify(program(Operation(Operator.EQ, (Variable("result"), literal(7)))))
    assert not stronger.proved  # Choosing 7 in one run cannot prove that every choice equals 7.
