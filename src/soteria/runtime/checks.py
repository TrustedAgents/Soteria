"""Shared contract and policy checks; every active phase is evaluated afresh."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.interfaces.policies import CheckPhase, trace_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.expressions import Evaluation, evaluate
from soteria.language.types import conforms
from soteria.language.values import FrozenMap
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.provenance_checks import check_argument_sources
from soteria.runtime.trace import TraceError, trace_bindings


class CheckStatus(str, Enum):
    SATISFIED = "satisfied"
    VIOLATED = "violated"
    PENDING = "pending"
    UNCHECKABLE = "uncheckable"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class CheckResult:
    id: str
    status: CheckStatus
    message: str = ""
    required_now: bool = True

    @property
    def blocks(self) -> bool:
        return self.required_now and self.status != CheckStatus.SATISFIED


def _result(identifier: str, evaluation: Evaluation, message: str = "") -> CheckResult:
    if evaluation.error:
        return CheckResult(identifier, CheckStatus.ERROR, evaluation.error)
    if evaluation.missing:
        return CheckResult(
            identifier, CheckStatus.UNCHECKABLE, f"Missing evidence: {sorted(evaluation.missing)}"
        )
    if not evaluation.is_true:
        return CheckResult(identifier, CheckStatus.VIOLATED, message or "Condition is false")
    return CheckResult(identifier, CheckStatus.SATISFIED)


def check_precondition(tool: ToolDefinition, arguments: FrozenMap) -> CheckResult:
    if not conforms(arguments, tool.parameters):
        return CheckResult(
            f"{tool.id}.arguments", CheckStatus.ERROR, "Arguments do not match the tool schema"
        )
    return _result(
        f"{tool.id}.requires",
        evaluate(tool.contract.requires, {"args": arguments}, {"args": tool.parameters}),
    )


def check_outcome(
    tool: ToolDefinition, arguments: FrozenMap, outcome: ToolOutcome
) -> tuple[CheckResult, ...]:
    if not conforms(arguments, tool.parameters):
        return (
            CheckResult(
                f"{tool.id}.arguments", CheckStatus.ERROR, "Arguments do not match the tool schema"
            ),
        )
    if outcome.status == OutcomeStatus.INVALID:
        return (CheckResult(f"{tool.id}.result", CheckStatus.ERROR, outcome.message),)
    if outcome.status != OutcomeStatus.SUCCESS:
        return ()  # No successful-return postcondition is activated.
    if not conforms(outcome.result, tool.result):
        return (
            CheckResult(
                f"{tool.id}.result", CheckStatus.ERROR, "Result does not match the tool schema"
            ),
        )
    return (
        _result(
            f"{tool.id}.ensures",
            evaluate(
                tool.contract.ensures,
                {"args": arguments, "result": outcome.result},
                {"args": tool.parameters, "result": tool.result},
            ),
        ),
    )


def check_policies(
    snapshot: ConfigurationSnapshot,
    task_type: str,
    context: FrozenMap,
    events: tuple[CallEvent, ...],
    phase: CheckPhase,
    *,
    pending: CallRequest | None = None,
) -> tuple[CheckResult, ...]:
    if not isinstance(phase, CheckPhase):
        raise TypeError("Unknown checking phase")
    if pending is not None and phase != CheckPhase.BEFORE_CALL:
        raise ValueError("Only a before-call check may include a tentative attempt")
    task = snapshot.task(task_type)
    policies = snapshot.applicable_policies(task_type)
    tools = {tool.id: tool for tool in snapshot.tools}
    schema = trace_schema(tools, task.context)
    error = ""
    bindings = None
    if not conforms(context, task.context):
        error = "Task context does not match its schema"
    else:
        try:
            bindings = trace_bindings(tools, context, events, pending)
        except TraceError as exc:
            error = str(exc)
    checks = []
    for policy in policies:
        if not policy.specifications:
            checks.append(
                CheckResult(
                    policy.id, CheckStatus.UNCHECKABLE, "Policy has no formal specification"
                )
            )
        for spec in policy.specifications:
            if phase not in spec.phases:
                checks.append(
                    CheckResult(
                        spec.id,
                        CheckStatus.PENDING,
                        "Scheduled for: " + ", ".join(item.value for item in spec.phases),
                        required_now=False,
                    )
                )
            elif error:
                checks.append(CheckResult(spec.id, CheckStatus.ERROR, error))
            else:
                result = _result(
                    spec.id,
                    evaluate(spec.formula, bindings, schema),
                    spec.message or policy.rule,
                )
                if result.status == CheckStatus.SATISFIED and spec.argument_sources:
                    result = check_argument_sources(spec, tools, events, pending)
                checks.append(result)
    return tuple(checks)
