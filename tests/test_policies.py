import pytest

from soteria.interfaces.policies import CheckPhase, Policy, Specification, policy_data, trace_schema
from soteria.interfaces.tasks import TaskType, task_data
from soteria.interfaces.tools import ToolDefinition
from soteria.language.expressions import (
    Field,
    Quantifier,
    QuantifierKind,
    Variable,
    infer_type,
    literal,
)
from soteria.language.types import Primitive, RecordType
from soteria.language.values import fingerprint


def test_application_and_task_specific_policies_have_explicit_applicability():
    spec = Specification("sample.rule.spec", literal(True))
    global_policy = Policy("sample.rule", "Always check", (spec,))
    task_policy = Policy("sample.cancel.rule", "Check cancellations", (spec,), ("sample.cancel",))
    assert global_policy.applies_to("sample.other")
    assert task_policy.applies_to("sample.cancel")
    assert not task_policy.applies_to("sample.other")


def test_finite_trace_formula_is_typed_against_registered_tool_logs():
    tool = ToolDefinition("sample.lookup", RecordType(), Primitive.INT)
    formula = Quantifier(
        QuantifierKind.ANY, "call", Field(Variable("results"), tool.id), literal(True)
    )
    assert infer_type(formula, trace_schema({tool.id: tool}, RecordType())) == Primitive.BOOL
    with pytest.raises(TypeError, match="Unknown record field"):
        infer_type(formula, trace_schema({}, RecordType()))


def test_mutations_cannot_drop_formulas_or_required_policy_sets():
    phases = [CheckPhase.FINISH]
    specs = [Specification("sample.spec", literal(True), phases)]
    task_ids = ["sample.cancel"]
    policy = Policy("sample.policy", "Require a witness", specs, task_ids)
    sets = ["sample.rules"]
    task = TaskType("sample.cancel", sets)
    before = (fingerprint(policy_data(policy)), fingerprint(task_data(task)))
    for items in (phases, specs, task_ids, sets):
        items.clear()
    assert before == (fingerprint(policy_data(policy)), fingerprint(task_data(task)))


def test_checking_phases_cannot_be_empty_or_unknown():
    with pytest.raises(ValueError):
        Specification("sample.spec", literal(True), ())
    with pytest.raises(ValueError):
        Specification("sample.spec", literal(True), ("sometimes",))
    with pytest.raises(TypeError):
        TaskType("sample.task", "sample.rules")
