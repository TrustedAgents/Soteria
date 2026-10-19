"""Compose independently supplied definitions into one pinned configuration."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from soteria.interfaces.plans import PlanLibrary
from soteria.interfaces.policies import Policy, PolicySet, policy_data, trace_schema
from soteria.interfaces.tasks import TaskType, task_data
from soteria.interfaces.tools import ToolCatalog, ToolDefinition, tool_data
from soteria.language.encoding import LANGUAGE_VERSION
from soteria.language.expressions import infer_type
from soteria.language.names import require_id, require_name
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import PlanDefinition
from soteria.language.types import Primitive, TypeDefinition, type_data
from soteria.language.validation import validate_library
from soteria.language.values import Value, fingerprint, freeze


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Component:
    kind: str
    namespace: str
    version: str
    definitions: tuple[str, ...]
    types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ConfigurationSnapshot:
    tools: tuple[ToolDefinition, ...]
    plans: tuple[PlanDefinition, ...]
    policies: tuple[Policy, ...]
    task_types: tuple[TaskType, ...]
    types: tuple[TypeDefinition, ...]
    components: tuple[Component, ...]
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "fingerprint", fingerprint(configuration_data(self)))

    def task(self, identifier: str) -> TaskType:
        for task in self.task_types:
            if task.id == identifier:
                return task
        raise ConfigurationError(f"Unknown task type: {identifier}")

    def applicable_policies(self, task_type: str) -> tuple[Policy, ...]:
        self.task(task_type)
        return tuple(policy for policy in self.policies if policy.applies_to(task_type))


def configuration_data(snapshot: ConfigurationSnapshot) -> Value:
    return freeze(
        {
            "language_version": LANGUAGE_VERSION,
            "tools": tuple(tool_data(item) for item in snapshot.tools),
            "plans": tuple(plan_data(item) for item in snapshot.plans),
            "policies": tuple(policy_data(item) for item in snapshot.policies),
            "tasks": tuple(task_data(item) for item in snapshot.task_types),
            "types": tuple(
                {"id": item.id, "type": type_data(item.type)} for item in snapshot.types
            ),
            "components": tuple(
                {
                    "kind": item.kind,
                    "namespace": item.namespace,
                    "version": item.version,
                    "definitions": item.definitions,
                    "types": item.types,
                }
                for item in snapshot.components
            ),
        }
    )


def load_configuration(
    *,
    tools: Iterable[ToolCatalog] = (),
    plans: Iterable[PlanLibrary] = (),
    policies: Iterable[PolicySet] = (),
    task_types: Iterable[TaskType] = (),
) -> ConfigurationSnapshot:
    definitions: dict[str, dict[str, object]] = {
        kind: {} for kind in ("tools", "plans", "policies", "types", "tasks")
    }
    identities: dict[tuple[str, str], tuple[str, str]] = {}
    components: dict[tuple[str, str], Component] = {}

    def register(kind: str, identifier: str, value: object, data: Value, origin: str) -> None:
        require_id(identifier)
        key = kind, identifier
        digest = fingerprint(data)
        if key in identities and identities[key][0] != digest:
            raise ConfigurationError(
                f"Conflicting {kind} ID {identifier} from {identities[key][1]} and {origin}"
            )
        identities[key] = digest, origin
        if kind in definitions:
            definitions[kind][identifier] = value

    for kind, sources, expected, encode in (
        ("tools", tools, ToolDefinition, tool_data),
        ("plans", plans, PlanDefinition, plan_data),
        ("policies", policies, Policy, policy_data),
    ):
        for source in sources:
            namespace, version = source.namespace, source.version
            require_id(namespace)
            require_name(version)
            members, types = tuple(getattr(source, kind)), tuple(source.types)
            for item in members:
                if not isinstance(item, expected):
                    raise ConfigurationError(f"Invalid {kind} definition in {namespace}")
                register(kind, item.id, item, encode(item), namespace)
                if isinstance(item, Policy):
                    for spec in policy_data(item)["specifications"]:
                        register("specifications", spec["id"], spec, spec, namespace)
            for typ in types:
                if not isinstance(typ, TypeDefinition):
                    raise ConfigurationError(f"Invalid type definition in {namespace}")
                register("types", typ.id, typ, type_data(typ.type), namespace)
            component = Component(
                kind,
                namespace,
                version,
                tuple(sorted({item.id for item in members})),
                tuple(sorted({typ.id for typ in types})),
            )
            key = kind, namespace
            if key in components and components[key] != component:
                raise ConfigurationError(f"Conflicting component definition: {kind} {namespace}")
            components[key] = component
    for task in task_types:
        if not isinstance(task, TaskType):
            raise ConfigurationError("Task categories must use TaskType")
        register("tasks", task.id, task, task_data(task), task.id)
    if not definitions["tasks"]:
        raise ConfigurationError("At least one task type is required")

    tool_map = definitions["tools"]
    validate_library(definitions["plans"], tool_map)
    for policy in definitions["policies"].values():
        unknown = set(policy.task_types) - definitions["tasks"].keys()
        if unknown:
            raise ConfigurationError(
                f"Policy {policy.id} refers to unknown tasks: {sorted(unknown)}"
            )
    policy_sets = {
        name: component for (kind, name), component in components.items() if kind == "policies"
    }
    for task in definitions["tasks"].values():
        unknown_sets = set(task.required_policy_sets) - policy_sets.keys()
        unknown_plans = set(task.relevant_plans) - definitions["plans"].keys()
        if unknown_sets or unknown_plans:
            raise ConfigurationError(
                f"Task {task.id} has unresolved sets {sorted(unknown_sets)} or plans {sorted(unknown_plans)}"
            )
        for namespace, component in policy_sets.items():
            members = tuple(
                definitions["policies"][identifier] for identifier in component.definitions
            )
            required = any(task.id in policy.task_types for policy in members)
            if required and namespace not in task.required_policy_sets:
                raise ConfigurationError(f"Task {task.id} omits required policy set {namespace}")
            if namespace in task.required_policy_sets and not any(
                p.applies_to(task.id) for p in members
            ):
                raise ConfigurationError(
                    f"Policy set {namespace} has no applicable rules for {task.id}"
                )
        schema = trace_schema(tool_map, task.context)
        for policy in definitions["policies"].values():
            if policy.applies_to(task.id):
                for spec in policy.specifications:
                    try:
                        if infer_type(spec.formula, schema) != Primitive.BOOL:
                            raise TypeError("Policy formulas must be boolean")
                        for source in spec.argument_sources:
                            source.validate(tool_map)
                    except (TypeError, ValueError) as exc:
                        raise ConfigurationError(
                            f"Specification {spec.id} for task {task.id}: {exc}"
                        ) from exc

    def ordered(kind: str) -> tuple:
        return tuple(definitions[kind][key] for key in sorted(definitions[kind]))

    return ConfigurationSnapshot(
        ordered("tools"),
        ordered("plans"),
        ordered("policies"),
        ordered("tasks"),
        ordered("types"),
        tuple(components[key] for key in sorted(components)),
    )
