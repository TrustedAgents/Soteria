from dataclasses import replace
from types import SimpleNamespace

import pytest

from soteria import (
    ConfigurationError,
    Effects,
    Policy,
    Specification,
    TaskType,
    ToolDefinition,
    load_configuration,
)
from soteria.language.expressions import Field, Quantifier, QuantifierKind, Variable, literal
from soteria.language.types import Primitive, RecordType, TypeDefinition

TOOL = ToolDefinition("sample.lookup", RecordType(), Primitive.INT, effects=Effects((), ()))
TASK = TaskType("sample.task")


def component(kind, *items, namespace=None, version="1", types=()):
    return SimpleNamespace(
        namespace=namespace or f"sample.{kind}",
        version=version,
        types=list(types),
        **{kind: list(items)},
    )


def test_independent_policy_set_can_constrain_external_tools():
    formula = Quantifier(
        QuantifierKind.ANY, "call", Field(Variable("results"), TOOL.id), literal(True)
    )
    policy = Policy("sample.policy", "Require lookup", (Specification("sample.spec", formula),))
    snapshot = load_configuration(
        tools=[component("tools", TOOL)],
        policies=[component("policies", policy)],
        task_types=[TASK],
    )
    assert snapshot.tools == (TOOL,)
    assert snapshot.applicable_policies(TASK.id) == (policy,)
    with pytest.raises(ConfigurationError, match="Unknown record field"):
        load_configuration(policies=[component("policies", policy)], task_types=[TASK])


def test_provider_mutation_and_same_version_content_changes():
    catalog = component("tools", TOOL)
    original = load_configuration(tools=[catalog], task_types=[TASK])
    catalog.tools[0] = replace(TOOL, description="New content, unchanged version")
    changed = load_configuration(tools=[catalog], task_types=[TASK])
    catalog.tools.clear()
    assert original.tools == (TOOL,)
    assert original.fingerprint != changed.fingerprint


def test_conflicting_ids_are_rejected_but_identical_definitions_can_be_shared():
    first = component("tools", TOOL, namespace="first.catalog")
    second = component("tools", TOOL, namespace="second.catalog")
    assert len(load_configuration(tools=[first, second], task_types=[TASK]).tools) == 1
    second.tools[0] = replace(TOOL, result=Primitive.STRING)
    with pytest.raises(ConfigurationError, match="first.catalog and second.catalog"):
        load_configuration(tools=[first, second], task_types=[TASK])


def test_task_cannot_omit_applicable_policy_set():
    global_rule = Policy(
        "sample.global", "Global rule", (Specification("sample.global.spec", literal(True)),)
    )
    task_rule = Policy(
        "sample.specific",
        "Task rule",
        (Specification("sample.task.spec", literal(True)),),
        (TASK.id,),
    )
    policies = [
        component("policies", global_rule, namespace="sample.global_rules"),
        component("policies", task_rule, namespace="sample.task_rules"),
    ]
    with pytest.raises(ConfigurationError, match="omits required"):
        load_configuration(policies=policies, task_types=[TASK])
    task = replace(TASK, required_policy_sets=("sample.task_rules",))
    other = TaskType("sample.other")
    snapshot = load_configuration(policies=policies, task_types=[task, other])
    assert snapshot.applicable_policies(task.id) == (global_rule, task_rule)
    assert snapshot.applicable_policies(other.id) == (global_rule,)


def test_component_order_does_not_change_fingerprint():
    first = component("tools", TOOL, namespace="a.tools")
    second = component("tools", replace(TOOL, id="sample.other"), namespace="b.tools")
    a = load_configuration(tools=[first, second], task_types=[TASK])
    b = load_configuration(tools=[second, first], task_types=[TASK])
    assert a.fingerprint == b.fingerprint


def test_shared_types_and_task_references_are_validated():
    typ = TypeDefinition("sample.Number", Primitive.INT)
    first = component("tools", TOOL, types=(typ,))
    second = component("policies", types=(typ,))
    assert load_configuration(tools=[first], policies=[second], task_types=[TASK]).types == (typ,)
    with pytest.raises(ConfigurationError, match="unresolved"):
        load_configuration(task_types=[replace(TASK, relevant_plans=("sample.missing",))])
    with pytest.raises(ConfigurationError, match="At least one"):
        load_configuration()


def test_specification_id_cannot_change_meaning_between_policy_sets():
    a = Policy("sample.a", "One", (Specification("sample.same", literal(True)),))
    b = Policy("sample.b", "Two", (Specification("sample.same", literal(False)),))
    with pytest.raises(ConfigurationError, match="Conflicting specifications"):
        load_configuration(policies=[component("policies", a, b)], task_types=[TASK])


def test_unformalized_policy_is_retained_for_admission_and_coverage():
    policy = Policy("sample.todo", "Not formalized yet", ())
    snapshot = load_configuration(policies=[component("policies", policy)], task_types=[TASK])
    assert snapshot.applicable_policies(TASK.id)[0].specifications == ()
