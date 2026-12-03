"""Shared contract and policy checks; every active phase is evaluated afresh."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from types import MappingProxyType

from soteria.interfaces.configuration import ConfigurationSnapshot
from soteria.interfaces.policies import CheckPhase, trace_schema
from soteria.interfaces.tools import ToolDefinition
from soteria.language.closure import checked_per_row
from soteria.language.expressions import (
    Evaluation,
    Field,
    Literal,
    Quantifier,
    Record,
    Variable,
    evaluate,
    evaluate_rows,
    infer_type,
)
from soteria.language.types import conforms
from soteria.language.values import FrozenMap
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.runtime.provenance_checks import check_argument_sources
from soteria.runtime.trace import TraceError, TraceIndex, trace_bindings

_programs = OrderedDict()
_program_lock = RLock()


def _dependencies(expr):
    """Exact log reads where visible; whole-log references conservatively use '*'."""
    if isinstance(expr, Literal):
        return frozenset()
    if isinstance(expr, Variable):
        return (
            frozenset({(expr.name, "*")}) if expr.name in ("attempts", "results") else frozenset()
        )
    if isinstance(expr, Field):
        if isinstance(expr.record, Variable) and expr.record.name in ("attempts", "results"):
            return frozenset({(expr.record.name, expr.name)})
        return _dependencies(expr.record)
    if isinstance(expr, Quantifier):
        return _dependencies(expr.source) | _dependencies(expr.predicate)
    children = (child for _, child in expr.fields) if isinstance(expr, Record) else expr.operands
    return frozenset().union(*(_dependencies(child) for child in children))


def _program(snapshot, task_type):
    key = snapshot.fingerprint, task_type
    with _program_lock:
        if key in _programs:
            _programs.move_to_end(key)
            return _programs[key]
    task = snapshot.task(task_type)
    policies = snapshot.applicable_policies(task_type)
    tools = MappingProxyType({tool.id: tool for tool in snapshot.tools})
    schema = MappingProxyType(trace_schema(tools, task.context))
    dependencies = {
        spec.id: _dependencies(spec.formula)
        for policy in policies
        for spec in policy.specifications
    }
    program = task, policies, tools, schema, dependencies
    with _program_lock:
        _programs[key] = program
        while len(_programs) > 128:
            _programs.popitem(last=False)
    return program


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
    task, policies, tools, schema, _ = _program(snapshot, task_type)
    if not any(phase in spec.phases for policy in policies for spec in policy.specifications):
        return _policy_results(policies, tools, events, phase, pending, "", lambda spec: None)
    error = ""
    bindings = None
    if not conforms(context, task.context):
        error = "Task context does not match its schema"
    else:
        try:
            bindings = trace_bindings(tools, context, events, pending)
        except TraceError as exc:
            error = str(exc)
    return _policy_results(
        policies,
        tools,
        events,
        phase,
        pending,
        error,
        lambda spec: evaluate(spec.formula, bindings, schema),
    )


def _policy_results(policies, tools, events, phase, pending, error, evaluation):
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
                    evaluation(spec),
                    spec.message or policy.rule,
                )
                if result.status == CheckStatus.SATISFIED and spec.argument_sources:
                    result = check_argument_sources(spec, tools, events, pending)
                checks.append(result)
    return tuple(checks)


class _Rows:
    """The appended rows of one per-row conjunct that have been evaluated."""

    __slots__ = ("done", "false", "missing", "error")

    def __init__(self):
        self.done, self.false, self.missing, self.error = 0, False, frozenset(), None

    def add(self, results):
        for result in results:
            self.done += 1
            if result.error is not None:
                self.error = result.error  # It ends every later evaluation, as in ``evaluate``.
                return
            if result.known and result.value is False:
                self.false = True
            else:
                self.missing |= result.missing


class PolicyChecker:
    """Session-local validated trace and conservative formula-result reuse.

    Append actual outcomes, never proposed calls. Instances belong to one pinned
    snapshot/task/context and are synchronized by their owning session. Arbitrary
    history prefixes use ``check``; the session can use ``check_current`` without
    rescanning an already validated prefix. Source-origin obligations always run
    at their historical authorization cutoffs, independently of formula caching.

    A formula that is a conjunction of past-local ``all(P(c) for c in log)``
    (``closure.checked_per_row``) is checked per row: ``P(c)`` is final once every
    row with an index up to ``c.index`` exists, which holds for each appended event,
    so each appended row is evaluated once. A pending row is evaluated at every
    check and never kept. Other formulas are re-evaluated when a log they read grows.
    """

    def __init__(self, snapshot, task_type, context):
        from soteria.language.values import freeze

        self.task, self.policies, self.tools, self.schema, self.dependencies = _program(
            snapshot, task_type
        )
        self.context = freeze(context)
        self._context_error = (
            ""
            if conforms(self.context, self.task.context)
            else "Task context does not match its schema"
        )
        self._per_row = {}
        self._reset()

    def _reset(self):
        self.index = TraceIndex(self.tools, self.context)
        self.events = []
        self.error = self._context_error
        self._evaluations = {}
        self._rows = {}

    def _conjuncts(self, spec):
        """Per-row conjuncts of ``spec``, or ``()`` to evaluate it whole."""
        conjuncts = self._per_row.get(spec.id)
        if conjuncts is None:
            conjuncts = checked_per_row(spec.formula)
            try:
                infer_type(spec.formula, self.schema)
            except (TypeError, ValueError, KeyError, IndexError):
                conjuncts = ()  # ``evaluate`` reports the error.
            self._per_row[spec.id] = conjuncts
        return conjuncts

    def _evaluate_per_row(self, spec, conjuncts, bindings, pending):
        """The value ``evaluate`` gives the conjunction, from rows evaluated once."""
        states = self._rows.setdefault(spec.id, tuple(_Rows() for _ in conjuncts))
        values = []
        for conjunct, state in zip(conjuncts, states, strict=True):
            log, tool = conjunct.source.record.name, conjunct.source.name
            rows = bindings[log][tool]
            appended = len(getattr(self.index, log)[tool])
            if state.error is None and state.done < appended:
                state.add(
                    evaluate_rows(conjunct, rows[state.done : appended], bindings, self.schema)
                )
            if state.error is not None:
                return Evaluation(error=state.error)
            false, missing = state.false, state.missing
            for result in evaluate_rows(conjunct, rows[appended:], bindings, self.schema):
                if result.error is not None:
                    return Evaluation(error=result.error)
                if result.known and result.value is False:
                    false = True
                else:
                    missing |= result.missing
            values.append((false, missing))
        if any(false for false, _ in values):
            return Evaluation(value=False)
        missing = frozenset().union(*(missing for _, missing in values))
        return Evaluation(missing=missing) if missing else Evaluation(value=True)

    def append(self, event):
        self.events.append(event)
        if not self.error:
            try:
                self.index.append(event)
            except TraceError as exc:
                # Invalid successful outcomes remain visible as errors forever in
                # this prefix; no subsequent witness can erase the bad event.
                self.error = str(exc)

    def check(self, events, phase, *, pending=None):
        events = tuple(events)
        if len(events) < len(self.events) or any(
            actual is not prior for actual, prior in zip(events, self.events)
        ):
            self._reset()
        for event in events[len(self.events) :]:
            self.append(event)
        return self.check_current(phase, pending=pending)

    def _signature(self, spec, pending):
        values = []
        for kind, tool in sorted(self.dependencies[spec.id]):
            logs = getattr(self.index, kind)
            values.append(
                tuple((name, len(logs[name])) for name in sorted(logs))
                if tool == "*"
                else len(logs[tool])
            )
            if kind == "attempts" and pending is not None and tool in ("*", pending.tool):
                values.append((pending, self.index.last_index + 1))
        return tuple(values)

    def check_current(self, phase, *, pending=None):
        if not isinstance(phase, CheckPhase):
            raise TypeError("Unknown checking phase")
        if pending is not None and phase != CheckPhase.BEFORE_CALL:
            raise ValueError("Only a before-call check may include a tentative attempt")
        if not any(
            phase in spec.phases for policy in self.policies for spec in policy.specifications
        ):
            return _policy_results(
                self.policies, self.tools, self.events, phase, pending, "", lambda spec: None
            )
        error = self.error
        bindings = None
        if not error:
            try:
                bindings = self.index.bindings(pending)
            except TraceError as exc:
                error = str(exc)

        def evaluation(spec):
            conjuncts = self._conjuncts(spec)
            if conjuncts:
                return self._evaluate_per_row(spec, conjuncts, bindings, pending)
            signature = self._signature(spec, pending)
            cached = self._evaluations.get(spec.id)
            if cached is not None and cached[0] == signature:
                return cached[1]
            value = evaluate(spec.formula, bindings, self.schema)
            self._evaluations[spec.id] = signature, value
            return value

        return _policy_results(
            self.policies, self.tools, self.events, phase, pending, error, evaluation
        )
