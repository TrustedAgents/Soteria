from __future__ import annotations

from soteria.plan import Plan
from soteria.verify.language.core import Spec, QCall
from soteria.verify.language.pgraph import provenance_graph_of, SolverTimeoutError
from loguru import logger
from collections import defaultdict

class Verifier:
    def __init__(self, plan: Plan):
        self.specs: list[Spec] = []
        self.plan = plan
        self.pgraph = provenance_graph_of(plan)
        self.proof_cache = defaultdict(dict)

    def add(self, spec: Spec) -> 'Verifier':
        """Add a specification predicate to be verified."""
        self.specs.append(spec)
        return self
    
    def check(self, spec: Spec) -> tuple[bool, str, str | None]:
        """Check a single spec.  Returns (passed, msg, fix_prompt).

        *fix_prompt* is ``None`` when the spec passes, otherwise a
        human-readable instruction describing how to fix the plan.

        The msg string is prefixed with ``PASS:``, ``FAIL:``, or
        ``TIMEOUT:`` to allow callers to distinguish genuine failures
        from solver resource exhaustion.
        """
        # Reset solver to base assertions to prevent state accumulation
        # across spec checks (Z3 internal state leaks through push/pop).
        self.pgraph.reset_solver()
        desc = spec.describe()
        logger.info(f"[Verify] Checking: {desc}")
        is_timeout = False
        try:
            err = spec.check(self.pgraph, {}, self.proof_cache)
        except SolverTimeoutError as e:
            # Safety net: catch any SolverTimeoutError not handled by
            # individual spec check methods, and produce informative feedback.
            err = str(e)
            is_timeout = True
        ok = err is None
        if ok:
            msg = f"PASS: {desc}"
            logger.success(f"[Verify]   {msg}")
            return ok, msg, None
        else:
            if is_timeout or "Solver timeout" in err or "timed out" in err:
                prefix = "TIMEOUT"
            else:
                prefix = "FAIL"
            msg = f"{prefix}: {desc} — {err}"
            timeout_fix = ""
            if "Solver timeout" in err or "timed out" in err:
                timeout_fix = (
                    "\n\nThe solver timed out during verification. This usually "
                    "means the plan has too many variables or states. To fix:\n"
                    "1. Wrap groups of related operations (especially foreach "
                    "and llm_eval blocks) in a sub-plan to encapsulate "
                    "intermediate variables.\n"
                    "2. Reduce the number of variables carried between states — "
                    "only keep what subsequent states actually need.\n"
                    "3. Ensure values passed to tool calls are directly derived "
                    "from prior tool outputs via variable assignment, not "
                    "re-inferred via llm_eval."
                )
            fix = spec.fix() + timeout_fix
            return ok, msg, fix
    
    def finish(self) -> None:
        self.pgraph.finish()

    def check_all(self) -> tuple[bool, list[tuple[Spec, bool, str, str | None]]]:
        """Verify all specs.  Returns (all_passed, [(spec, passed, msg, fix_prompt), ...])."""
        results: list[tuple[Spec, bool, str, str | None]] = []
        all_ok = True
        for spec in self.specs:
            ok, msg, fix_prompt = self.check(spec)
            if not ok:
                all_ok = False
            results.append((spec, ok, msg, fix_prompt))
        return all_ok, results


def check_contract_coverage(
    specs: list[Spec],
    tool_registry,
) -> list[str]:
    """Check that tools referenced in specs have adequate contracts.

    Returns a list of warning strings for tools that have only
    ``"placeholder"`` or ``"type-inferred"`` contracts but appear in
    safety specifications.
    """
    # Collect action names referenced in specs
    spec_actions: set[str] = set()
    _collect_actions(specs, spec_actions)

    warnings: list[str] = []
    for action in sorted(spec_actions):
        td = tool_registry.defs.get(action)
        if td is None:
            continue
        source = td.contract_source or "placeholder"
        if source == "placeholder":
            warnings.append(
                f"Tool '{action}' is referenced in safety specs but has no "
                f"contract (pre/post are both 'true'). The verifier cannot "
                f"prove properties about this tool's behavior. "
                f"Consider adding explicit pre/post conditions."
            )
        elif source == "type-inferred":
            warnings.append(
                f"Tool '{action}' is referenced in safety specs but only has "
                f"a type-inferred contract. The verifier may not be able to "
                f"prove semantic properties. Consider adding an explicit "
                f"postcondition."
            )
    return warnings


def _collect_actions(nodes: list, actions: set[str]) -> None:
    """Recursively collect action names from QCall quantifiers in spec trees."""
    for node in nodes:
        if isinstance(node, QCall):
            actions.add(node.action)
        # ForallCall / ExistsCall have a qcall attribute
        qcall = getattr(node, "qcall", None)
        if qcall is not None and isinstance(qcall, QCall):
            actions.add(qcall.action)
        # Walk child specs, including quantifier filters such as ``where``.
        for attr in ("body", "premise", "conclusion", "child", "where"):
            child = getattr(node, attr, None)
            if child is not None:
                _collect_actions([child], actions)
        # And/Or have children
        children = getattr(node, "children", None)
        if children is not None:
            _collect_actions(list(children), actions)
