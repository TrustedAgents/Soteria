"""Policies link human-readable requirements to phase-specific formulas."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from soteria.interfaces.provenance import ArgumentSource
from soteria.interfaces.tools import ToolDefinition
from soteria.language.encoding import expression_data
from soteria.language.expressions import Expr, require_expr
from soteria.language.names import require_id
from soteria.language.types import Primitive, RecordType, SequenceType, Type, TypeDefinition
from soteria.language.values import Value, freeze


class CheckPhase(str, Enum):
    BEFORE_CALL = "before_call"
    AFTER_CALL = "after_call"
    FINISH = "finish"


@dataclass(frozen=True, slots=True)
class Specification:
    id: str
    formula: Expr
    phases: tuple[CheckPhase, ...] = (
        CheckPhase.BEFORE_CALL,
        CheckPhase.AFTER_CALL,
        CheckPhase.FINISH,
    )
    message: str = ""
    argument_sources: tuple[ArgumentSource, ...] = ()

    def __post_init__(self) -> None:
        require_id(self.id)
        require_expr(self.formula)
        phases = tuple(self.phases)
        if not phases or any(not isinstance(phase, CheckPhase) for phase in phases):
            raise ValueError("A specification needs explicit supported checking phases")
        object.__setattr__(
            self, "phases", tuple(sorted(set(phases), key=lambda phase: phase.value))
        )
        if type(self.message) is not str:
            raise TypeError("Specification message must be a string")
        sources = tuple(self.argument_sources)
        if any(not isinstance(source, ArgumentSource) for source in sources):
            raise TypeError("Argument sources must use ArgumentSource")
        object.__setattr__(self, "argument_sources", sources)


@dataclass(frozen=True, slots=True)
class Policy:
    id: str
    rule: str
    specifications: tuple[Specification, ...]
    task_types: tuple[str, ...] = ()  # Empty means application-wide.

    def __post_init__(self) -> None:
        require_id(self.id)
        if type(self.rule) is not str or not self.rule:
            raise ValueError("Policy needs a human-readable rule")
        specifications = tuple(self.specifications)
        if any(not isinstance(spec, Specification) for spec in specifications):
            raise TypeError("Policy specifications must use the public definition type")
        if len({spec.id for spec in specifications}) != len(specifications):
            raise ValueError("Duplicate specification ID in policy")
        if type(self.task_types) not in (tuple, list):
            raise TypeError("Policy applicability must be a sequence of task type IDs")
        for task in self.task_types:
            require_id(task)
        object.__setattr__(
            self, "specifications", tuple(sorted(specifications, key=lambda spec: spec.id))
        )
        object.__setattr__(self, "task_types", tuple(sorted(set(self.task_types))))

    def applies_to(self, task_type: str) -> bool:
        return not self.task_types or task_type in self.task_types


class PolicySet(Protocol):
    namespace: str
    version: str
    types: tuple[TypeDefinition, ...]
    policies: tuple[Policy, ...]


def trace_schema(tools: Mapping[str, ToolDefinition], task: RecordType) -> dict[str, Type]:
    """Separate attempted calls from typed successful results, correlated by index."""
    attempts = []
    results = []
    for identifier, tool in sorted(tools.items()):
        attempts.append(
            (
                identifier,
                SequenceType(
                    RecordType(
                        (
                            ("args", tool.parameters),
                            ("index", Primitive.INT),
                        )
                    )
                ),
            )
        )
        results.append(
            (
                identifier,
                SequenceType(
                    RecordType(
                        (
                            ("args", tool.parameters),
                            ("index", Primitive.INT),
                            ("result", tool.result),
                        )
                    )
                ),
            )
        )
    return {
        "attempts": RecordType(tuple(attempts)),
        "results": RecordType(tuple(results)),
        "task": task,
    }


def effect_schema(
    tools: Mapping[str, ToolDefinition], parameters: RecordType, result: Type
) -> dict[str, Type]:
    """Schema of a plan contract's effect clause: ``args``, ``result`` and ``added``.

    ``added`` has the ``attempts`` and ``results`` logs of ``trace_schema`` and
    holds only the rows one invocation of the plan appends.
    """
    trace = trace_schema(tools, RecordType())
    added = RecordType((("attempts", trace["attempts"]), ("results", trace["results"])))
    return {"args": parameters, "result": result, "added": added}


def policy_data(policy: Policy) -> Value:
    return freeze(
        {
            "id": policy.id,
            "rule": policy.rule,
            "task_types": policy.task_types,
            "specifications": tuple(
                {
                    "id": spec.id,
                    "formula": expression_data(spec.formula),
                    "phases": tuple(phase.value for phase in spec.phases),
                    "message": spec.message,
                    "argument_sources": tuple(source.to_data() for source in spec.argument_sources),
                }
                for spec in policy.specifications
            ),
        }
    )
