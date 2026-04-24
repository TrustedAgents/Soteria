"""Runtime spec guard for PVSG execution.

Checks specifications against a growing execution trace using
:class:`_TraceEvaluator`.  Specs are classified per-action as
*safety* (prefix-closed — violations are permanent) or *liveness*
(may be satisfied by future actions).

Safety specs are checked **pre-execution** to block unsafe actions.
Liveness specs are checked at **trace completion** with recovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from loguru import logger

from soteria.verify.language.core import (
    Spec,
    ForallCall, ExistsCall,
    And, Or, Not, Implies,
    HappensBefore,
    QCall,
)
from soteria.verify.trace import (
    TraceStep, _TraceEvaluator, _Unresolved,
)
from soteria.verify.verifier import _collect_actions

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from soteria.utils.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Spec violation
# ---------------------------------------------------------------------------

@dataclass
class SpecViolation:
    """A detected spec violation from the runtime guard."""
    spec: Spec
    spec_description: str
    error: str
    fix_hint: str | None
    statically_verified: bool


# ---------------------------------------------------------------------------
# Per-action safety/liveness classification
# ---------------------------------------------------------------------------

def classify_spec_for_action(
    spec: Spec, action: str,
) -> Literal["safety", "liveness", "irrelevant"]:
    """Classify a spec's relationship to a specific action.

    - **safety**: the spec has an outer ``ForAll(c:action, body)`` where
      ``body`` only requires predecessors (via ``happens_before(X, c)``).
      A violation from this action is permanent.
    - **liveness**: ``body`` requires successors
      (via ``happens_before(c, X)``).  May be satisfied later.
    - **irrelevant**: the spec doesn't quantify over this action at
      the outermost level.
    """
    if isinstance(spec, ForallCall):
        if spec.qcall.action == action:
            return _classify_body(spec.body, spec.qcall.name)
        return "irrelevant"

    if isinstance(spec, ExistsCall):
        if spec.qcall.action == action:
            return "liveness"
        return "irrelevant"

    if isinstance(spec, (And, Or)):
        classifications = set()
        for child in spec.children:
            c = classify_spec_for_action(child, action)
            if c != "irrelevant":
                classifications.add(c)
        if not classifications:
            return "irrelevant"
        if "safety" in classifications:
            return "safety"
        return "liveness"

    if isinstance(spec, Implies):
        return classify_spec_for_action(spec.conclusion, action)

    if isinstance(spec, Not):
        return classify_spec_for_action(spec.child, action)

    actions: set[str] = set()
    _collect_actions([spec], actions)
    if action in actions:
        return "safety"
    return "irrelevant"


def _classify_body(
    body: Spec, outer_qcall_name: str,
) -> Literal["safety", "liveness"]:
    """Classify the body of a ForallCall binding ``outer_qcall_name``."""
    if isinstance(body, HappensBefore):
        if body.after.name == outer_qcall_name:
            return "safety"
        if body.before.name == outer_qcall_name:
            return "liveness"
        return "safety"

    if isinstance(body, ExistsCall):
        return _classify_body(body.body, outer_qcall_name)

    if isinstance(body, And):
        for child in body.children:
            if _classify_body(child, outer_qcall_name) == "liveness":
                return "liveness"
        return "safety"

    if isinstance(body, Or):
        all_liveness = all(
            _classify_body(child, outer_qcall_name) == "liveness"
            for child in body.children
        )
        return "liveness" if all_liveness else "safety"

    if isinstance(body, Implies):
        return _classify_body(body.conclusion, outer_qcall_name)

    if isinstance(body, Not):
        inner = _classify_body(body.child, outer_qcall_name)
        return "liveness" if inner == "safety" else "safety"

    return "safety"


# ---------------------------------------------------------------------------
# Spec Guard
# ---------------------------------------------------------------------------

from soteria.verify.trace import _UNRESOLVED as _UNRESOLVED_SENTINEL


class _PVSGTraceEvaluator(_TraceEvaluator):
    """Evaluator for PVSG runtime checking.

    Uses the base class's heuristic ``_eval_value_flows`` (which falls
    back to ``_value_derived_from`` for structural matching) but treats
    failures as advisory — logs them but does not block execution.
    """

    def _eval_value_flows(self, spec, env):
        err = super()._eval_value_flows(spec, env)
        if err is not None:
            logger.warning(f"[PVSG] value_flows advisory (not blocking): {err}")
        return None


class SpecGuard:
    """Runtime spec guard for PVSG execution.

    Uses :class:`_TraceEvaluator` to check specs against a growing
    trace.  Safety specs are checked pre-execution; liveness specs
    are checked at trace completion.
    """

    def __init__(
        self,
        specs: list[tuple[Spec, bool]],
        tool_registry: ToolRegistry,
    ):
        self._specs = specs
        self._tool_registry = tool_registry
        self._trace: list[TraceStep] = []
        self._action_spec_index: dict[str, list[tuple[Spec, bool, str]]] = {}
        self._pre_checked_specs: set[int] = set()
        self._build_action_index()

    def _build_action_index(self) -> None:
        for spec, verified in self._specs:
            actions: set[str] = set()
            _collect_actions([spec], actions)
            for action in actions:
                classification = classify_spec_for_action(spec, action)
                if classification != "irrelevant":
                    self._action_spec_index.setdefault(action, []).append(
                        (spec, verified, classification)
                    )

    def check_proposed_action(
        self,
        action: str,
        args: dict[str, Any],
    ) -> SpecViolation | None:
        """Pre-execution safety check.

        Builds a tentative :class:`TraceStep` with
        ``output=_UNRESOLVED_SENTINEL`` and checks safety specs.
        """
        relevant = self._action_spec_index.get(action, [])
        safety_specs = [
            (spec, verified)
            for spec, verified, cls in relevant
            if cls == "safety"
        ]
        if not safety_specs:
            return None

        inputs = list(args.items())
        tentative = TraceStep(
            state="pvsg",
            inputs=inputs,
            action=action,
            output=_UNRESOLVED_SENTINEL,
        )
        tentative_trace = self._trace + [tentative]
        evaluator = _PVSGTraceEvaluator(tentative_trace, self._tool_registry)

        self._pre_checked_specs.clear()
        for spec, verified in safety_specs:
            err = evaluator.check(spec)
            if err is not None:
                fix_hint = None
                try:
                    fix_hint = spec.fix()
                except Exception:
                    pass
                return SpecViolation(
                    spec=spec,
                    spec_description=spec.describe(),
                    error=err,
                    fix_hint=fix_hint,
                    statically_verified=verified,
                )
            self._pre_checked_specs.add(id(spec))
        return None

    def commit_action(
        self,
        action: str,
        args: dict[str, Any],
        result: Any,
    ) -> SpecViolation | None:
        """Commit an executed action and run post-execution checks.

        The concrete ``result`` is now available, so output-dependent
        specs can be evaluated exactly.
        """
        inputs = list(args.items())
        step = TraceStep(
            state="pvsg",
            inputs=inputs,
            action=action,
            output=result,
        )
        self._trace.append(step)

        relevant = self._action_spec_index.get(action, [])
        # N6: only re-check specs that weren't fully evaluated pre-execution
        safety_specs = [
            (spec, verified)
            for spec, verified, cls in relevant
            if cls == "safety" and id(spec) not in self._pre_checked_specs
        ]
        self._pre_checked_specs.clear()
        if not safety_specs:
            return None

        evaluator = _PVSGTraceEvaluator(self._trace, self._tool_registry)
        for spec, verified in safety_specs:
            err = evaluator.check(spec)
            if err is not None:
                fix_hint = None
                try:
                    fix_hint = spec.fix()
                except Exception:
                    pass
                return SpecViolation(
                    spec=spec,
                    spec_description=spec.describe(),
                    error=err,
                    fix_hint=fix_hint,
                    statically_verified=verified,
                )
        return None

    def check_liveness(self) -> list[SpecViolation]:
        """Check ALL specs on the final trace.

        Returns violations for any spec that fails, including
        unfulfilled liveness obligations.
        """
        evaluator = _PVSGTraceEvaluator(self._trace, self._tool_registry)
        violations: list[SpecViolation] = []
        for spec, verified in self._specs:
            err = evaluator.check(spec)
            if err is not None:
                fix_hint = None
                try:
                    fix_hint = spec.fix()
                except Exception:
                    pass
                violations.append(SpecViolation(
                    spec=spec,
                    spec_description=spec.describe(),
                    error=err,
                    fix_hint=fix_hint,
                    statically_verified=verified,
                ))
        return violations

    @property
    def trace(self) -> list[TraceStep]:
        return list(self._trace)

    def prepopulate_trace(self, steps: list[TraceStep]) -> None:
        """Pre-populate committed trace with prior execution steps."""
        self._trace.extend(steps)
