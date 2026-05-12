from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from soteria.plan import Plan
from soteria.verify.language.core import Spec, QCall
from soteria.verify.language.pgraph import provenance_graph_of, SolverTimeoutError
from soteria.utils.exceptions import VerificationError
from soteria.utils.unrolling import unroll_loops
from loguru import logger
from collections import defaultdict

if TYPE_CHECKING:
    from soteria.utils.registry import ToolRegistry


class Verifier:
    """Specification verifier.

    By default uses the Z3 provenance-graph backend.  Pass
    ``backend="dafny"`` to route all checks through the Dafny backend
    instead (well-formedness + specs in a single ``dafny verify`` call).
    """

    def __init__(self, plan: Plan, backend: str = "z3"):
        self.specs: list[Spec] = []
        self.plan = plan
        self.backend = backend
        if backend == "z3":
            self.pgraph = provenance_graph_of(plan)
            self.proof_cache = defaultdict(dict)
        else:
            self.pgraph = None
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
        if self.backend == "dafny":
            self.specs = [spec]
            all_ok, results = self._check_all_dafny()
            if results:
                _, ok, msg, fix = results[0]
                return ok, msg, fix
            return True, f"PASS: {spec.describe()}", None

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
            timed_out = is_timeout or "Solver timeout" in err or "timed out" in err
            if timed_out:
                prefix = "TIMEOUT"
            else:
                prefix = "FAIL"
            msg = f"{prefix}: {desc} — {err}"
            timeout_fix = ""
            if timed_out:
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
        if self.pgraph is not None:
            self.pgraph.finish()

    def check_all(self) -> tuple[bool, list[tuple[Spec, bool, str, str | None]]]:
        """Verify all specs.  Returns (all_passed, [(spec, passed, msg, fix_prompt), ...])."""
        if self.backend == "dafny":
            return self._check_all_dafny()

        results: list[tuple[Spec, bool, str, str | None]] = []
        all_ok = True
        for spec in self.specs:
            ok, msg, fix_prompt = self.check(spec)
            if not ok:
                all_ok = False
            results.append((spec, ok, msg, fix_prompt))
        return all_ok, results

    def _check_all_dafny(self) -> tuple[bool, list[tuple[Spec, bool, str, str | None]]]:
        """Run all checks via the Dafny backend in a single invocation."""
        from soteria.verify.dafny import verify_plan_dafny
        result = verify_plan_dafny(self.plan, self.specs)
        results: list[tuple[Spec, bool, str, str | None]] = []
        if result.passed:
            for spec in self.specs:
                desc = spec.describe()
                results.append((spec, True, f"PASS: {desc}", None))
            return True, results
        else:
            all_ok = True
            matched_specs: set[int] = set()
            # Collect unmatched errors to report separately at the end.
            unmatched_errors: list = []

            for err in result.errors:
                if err.spec == "Safety":
                    # Try to match to a spec by description substring in the
                    # error message.  The @vc annotation stores spec.describe()
                    # verbatim so this is a reliable signal when present.
                    matched = False
                    for i, spec in enumerate(self.specs):
                        if i not in matched_specs:
                            desc = spec.describe()
                            if desc in err.msg:
                                results.append((spec, False, f"FAIL: {desc} — {err.msg}", err.fix))
                                matched_specs.add(i)
                                all_ok = False
                                matched = True
                                break
                    if not matched:
                        # Could not attribute to any spec — accumulate for
                        # reporting as an unattributed error below.
                        unmatched_errors.append(err)
                        all_ok = False
                else:
                    # Well-formedness / progress error — not tied to a specific
                    # safety spec.  Accumulate as unattributed.
                    unmatched_errors.append(err)
                    all_ok = False

            # Report unattributed errors.  We attach them to the first spec
            # only as a tuple-type carrier (callers iterate the list); the
            # message makes clear that attribution failed.
            for err in unmatched_errors:
                msg = (
                    f"FAIL [unattributed Dafny error, spec={err.spec}]: {err.msg}"
                )
                fix = err.fix or None
                if self.specs:
                    # Use first spec as carrier so the tuple type is satisfied.
                    # Callers should not infer spec identity from this slot when
                    # the message starts with "FAIL [unattributed".
                    results.append((self.specs[0], False, msg, fix))
                else:
                    # No specs registered — log and skip adding to results
                    # (nothing meaningful to attach to).
                    logger.warning(f"[Verify/Dafny] {msg}")

            # Mark unmatched specs as passed
            for i, spec in enumerate(self.specs):
                if i not in matched_specs and not any(
                    r[0] is spec for r in results
                ):
                    desc = spec.describe()
                    results.append((spec, True, f"PASS: {desc}", None))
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


@dataclass
class PartialVerificationResult:
    """Result of partial plan verification.

    Splits specs into verified (statically proven) and unverified
    (failed static proof but may be checkable at runtime).  Both sets
    are passed to the runtime :class:`SpecGuard` for monitoring.
    """
    plan: Plan
    verified_specs: list[Spec] = field(default_factory=list)
    unverified_specs: list[Spec] = field(default_factory=list)
    unverified_reasons: list[tuple[Spec, str, str | None]] = field(default_factory=list)
    well_formedness_passed: bool = True
    well_formedness_error: str | None = None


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


# ---------------------------------------------------------------------------
# Unified verification pipeline
# ---------------------------------------------------------------------------

def verify_plan(
    plan: Plan,
    specs: list[Spec] | None = None,
    backend: str | None = None,
    tool_registry: ToolRegistry | None = None,
    unrolling_bound: int | None = 5,
    trajectory_replay=None,
) -> Plan:
    """Verify a plan for well-formedness and spec compliance.

    Parameters
    ----------
    plan : Plan
        A compiled plan (``analyze()`` will be called internally).
        If already unrolled, pass ``unrolling_bound=None`` to skip.
    specs : list[Spec] | None
        Safety specifications to check.
    backend : str | None
        ``"z3"`` or ``"dafny"``.  ``None`` reads from settings
        (default ``"dafny"``).
    tool_registry : ToolRegistry | None
        Needed for contract coverage warnings (Z3 backend) and for
        deriving contracts for pre-called actions (Dafny backend).
    unrolling_bound : int | None
        Loop unrolling depth.  ``None`` skips unrolling (plan used as-is).
    trajectory_replay
        Replay-ready representation of the prior trajectory.  The Dafny
        backend uses this to replay prior calls as actual method
        invocations, establishing postconditions and ghost state.

    Returns
    -------
    Plan
        The (possibly unrolled) plan post-analysis.

    Raises
    ------
    VerificationError
        On any well-formedness or spec failure.
    """
    from soteria.settings import resolve_verifier_backend
    backend = resolve_verifier_backend(backend)

    specs = specs or []
    if unrolling_bound is not None:
        target = unroll_loops(plan, unrolling_bound)
    else:
        target = plan
    prefix = f"{target.name} failed verification"

    _check_well_formedness(target, prefix)

    if backend == "dafny":
        _run_dafny_backend(target, specs, prefix,
                           tool_registry=tool_registry,
                           trajectory_replay=trajectory_replay)
    else:
        _run_z3_backend(target, specs, prefix, tool_registry)

    return target


def verify_plan_partial(
    plan: Plan,
    specs: list[Spec] | None = None,
    backend: str | None = None,
    tool_registry: ToolRegistry | None = None,
    unrolling_bound: int | None = 5,
) -> PartialVerificationResult:
    """Verify a plan, tolerating spec failures.

    Well-formedness failures still raise :class:`VerificationError`
    (structurally broken plans can't be executed).  Spec failures are
    collected and returned in the result rather than raising.

    Both verified and unverified specs should be passed to the runtime
    :class:`SpecGuard` — a spec that fails static proof may still be
    checkable at runtime via trace evaluation.
    """
    from soteria.settings import resolve_verifier_backend
    backend = resolve_verifier_backend(backend)

    specs = specs or []
    if unrolling_bound is not None:
        target = unroll_loops(plan, unrolling_bound)
    else:
        target = plan

    prefix = f"{target.name} failed verification"

    # Well-formedness: still hard-fails
    _check_well_formedness(target, prefix)

    if not specs:
        return PartialVerificationResult(plan=target)

    # Run backend to get per-spec results
    verified: list[Spec] = []
    unverified: list[Spec] = []
    unverified_reasons: list[tuple[Spec, str, str | None]] = []

    if backend == "dafny":
        use_z3_fallback = False
        try:
            verifier = Verifier(target, backend="dafny")
            verifier.specs = list(specs)
            _all_ok, results = verifier.check_all()
            for spec, ok, msg, fix_prompt in results:
                if ok:
                    verified.append(spec)
                else:
                    unverified.append(spec)
                    unverified_reasons.append((spec, msg, fix_prompt))
        except ValueError as exc:
            if "cyclic" in str(exc).lower() or "back-edge" in str(exc).lower():
                logger.warning(
                    f"[Verify/partial] Dafny backend rejected cyclic plan "
                    f"'{target.name}'; falling back to Z3 backend for specs."
                )
                use_z3_fallback = True
            else:
                raise
        if not use_z3_fallback:
            pass  # already processed above
        else:
            backend = "z3"  # fall through to Z3 block below
    if backend == "z3":
        # Z3 backend: run progress checks first (non-fatal in partial mode)
        from soteria.verify.progress import (
            guard_feasible,
            precondition_feasible,
            ensures_hold,
        )
        for check_fn, label in [
            (guard_feasible, "GuardFeasibility"),
            (precondition_feasible, "PreconditionFeasibility"),
            (ensures_hold, "EnsuresPostcondition"),
        ]:
            ok, msg = check_fn(target)
            if not ok:
                logger.warning(f"[Verify/partial] {label} check failed: {msg}")

        if tool_registry is not None:
            for w in check_contract_coverage(specs, tool_registry):
                logger.warning(f"[Contract coverage] {w}")

        verifier = Verifier(target, backend="z3")
        for s in specs:
            verifier.add(s)
        _all_ok, results = verifier.check_all()
        verifier.finish()
        for spec, ok, msg, fix_prompt in results:
            if ok:
                verified.append(spec)
            else:
                unverified.append(spec)
                unverified_reasons.append((spec, msg, fix_prompt))

    if unverified:
        logger.info(
            f"[Verify/partial] {len(verified)}/{len(specs)} specs verified, "
            f"{len(unverified)} unverified"
        )
    else:
        logger.info("[Verify/partial] All specs verified.")

    return PartialVerificationResult(
        plan=target,
        verified_specs=verified,
        unverified_specs=unverified,
        unverified_reasons=unverified_reasons,
    )


def _check_well_formedness(plan: Plan, prefix: str) -> None:
    from soteria.verify.progress import structurally_reach

    for t in plan.transitions:
        if t.llm_eval_spec is not None:
            continue
        if t.foreach_spec is not None:
            continue
        if t.action not in plan.actions:
            raise VerificationError(
                f"{prefix}: Transition action {t.action!r} not in plan actions {plan.actions}",
                spec="Well-formedness",
                fix=f"The transition from {t.src!r} to {t.dst!r} uses action "
                    f"{t.action!r}, which is not a known action. "
                    f"Use only actions from the available set: "
                    f"{', '.join(sorted(plan.actions))}.",
            )

    logger.info("Analyzing ...")
    plan.analyze()

    # Check that all declared output variables are actually assigned
    if plan.output_vars:
        all_declared: set[str] = set(plan.input_names or [])
        for _sl, type_ctx in plan.typing_ctx.items():
            all_declared.update(type_ctx.keys())
        unassigned = [name for name in plan.output_vars if name not in all_declared]
        if unassigned:
            raise VerificationError(
                f"{prefix}: output variable(s) {unassigned} declared in "
                f"Outputs(...) but never assigned in the plan.",
                spec="UnassignedOutput",
                fix=f"The output variable(s) {unassigned} are declared in "
                    f"Outputs(...) but no state assigns them. Use "
                    f"'{unassigned[0]} = call(...)' or "
                    f"'{unassigned[0]} = llm_eval(...)' to assign "
                    f"{'each of them' if len(unassigned) > 1 else 'it'} "
                    f"before reaching an accepting state.",
            )

    if plan.initial_states.intersection(plan.halting):
        raise VerificationError(
            f"{prefix}: initial state is halting. there is no feasible plan for the given task and specifications.",
            spec="Adversarial",
            fix="The initial state immediately halts, meaning the plan does nothing. "
                "Re-read the task and available actions, then build a plan that "
                "actually performs the required steps before reaching a terminal state.",
        )

    if len(plan.accepting) == 0 and len(plan.halting) == 0:
        raise VerificationError(
            f"{prefix}: no accepting states and halting states.",
            spec="NoAcceptingState",
            fix="The plan has no accepting (success) states. "
                "If the task violates the policy or there is no tool that can complete it, mark the initial state also as `halting`"
                "Otherwise, ensure that at least one "
                "execution path leads to a state marked as accepting. Check that "
                "the plan includes the necessary actions and guards to reach a successful outcome.",
        )

    if len(plan.accepting) == 0 and len(plan.halting) > 0:
        raise VerificationError(
            f"{prefix}: only halting states - no success path exists.",
            spec="Adversarial",
            fix="The plan has no accepting (success) states, only halting states. "
                "This means every execution path ends in failure. "
                "Consider these approaches:\n"
                "1. **Partial completion**: If only PART of the task violates policy, "
                "complete the achievable parts and halt only when you encounter "
                "the impossible sub-task. Create separate branches: one leading to "
                "'accepting' for successful cases, one to 'halting' for policy violations.\n"
                "2. **Clarify requirements**: If the user's request is ambiguous, use "
                "llm_eval to extract/clarify intent before deciding to halt.\n"
                "3. **Use sub-plans**: Check if available sub-plans can handle parts of "
                "the task. Invoke them where applicable.\n"
                "4. **Only halt for genuine impossibility**: Halting should be reserved "
                "for cases where NO action can satisfy the user's core request.",
        )

    logger.info("[Verify] Checking structural reachability ...")
    reach_ok, dead_ends = structurally_reach(plan)
    if not reach_ok:
        dead_end_list = ", ".join(sorted(dead_ends))
        raise VerificationError(
            f"{prefix}: the following reachable states "
            f"cannot reach any accepting/halting state: {dead_end_list}",
            spec="StructuralReach",
            fix=f"The states [{dead_end_list}] are dead ends — they are reachable "
                f"from the initial state but have no path to an accepting or "
                f"halting state. Add transitions from these states so that they "
                f"can eventually reach an accepting or halting state.",
        )


def _run_dafny_backend(
    plan: Plan,
    specs: list[Spec],
    prefix: str,
    *,
    tool_registry: ToolRegistry | None = None,
    trajectory_replay=None,
) -> None:
    from soteria.verify.dafny import verify_plan_dafny

    logger.info("[Verify/Dafny] Running Dafny verification...")
    try:
        dafny_result = verify_plan_dafny(
            plan, specs,
            tool_registry=tool_registry,
            trajectory_replay=trajectory_replay,
        )
    except ValueError as exc:
        if "cyclic" in str(exc).lower() or "back-edge" in str(exc).lower():
            raise VerificationError(
                f"{prefix}: {exc}",
                spec="CyclicPlan",
                fix=(
                    "The plan contains cycles (back-edges) that the Dafny backend "
                    "cannot handle. Either switch to the Z3 backend "
                    "(`backend='z3'`) or restructure the plan to eliminate cycles "
                    "by unrolling loops manually."
                ),
            ) from exc
        raise
    if not dafny_result.passed:
        # If the Dafny binary itself couldn't start (GLIBC mismatch, missing lib, etc.),
        # automatically fall back to the Z3 backend.
        startup_errors = [e for e in dafny_result.errors if e.spec == "DafnyStartupError"]
        if startup_errors:
            logger.warning(
                f"[Dafny] Binary startup failure: {startup_errors[0].msg}. "
                "Falling back to Z3 backend."
            )
            _run_z3_backend(plan, specs, prefix, tool_registry)
            return

        # Surface translation errors (emitter bugs) before verification errors
        translation_errors = [e for e in dafny_result.errors
                              if e.spec == "DafnyTranslationError"]
        if translation_errors:
            details = "\n".join(
                f"  line {e.line}: {e.msg}" for e in translation_errors
            )
            raise RuntimeError(
                f"Dafny emitter produced invalid code for plan "
                f"'{plan.name}':\n{details}\n\n"
                f"This is a bug in the Dafny backend, not a plan issue."
            )
        errors = dafny_result.errors
        if not errors:
            # Dafny returned non-zero but no structured errors were parsed.
            # This typically means the plan has expressions that Dafny cannot
            # prove from the opaque {:axiom} tool contracts (e.g. checking
            # fields of tool return values). Surface the raw output so the
            # planner has something actionable.
            raw_snippet = dafny_result.raw_output.strip()[-1200:] if dafny_result.raw_output else "(no output)"
            raise VerificationError(
                f"{prefix}: Dafny could not verify the plan. "
                f"This is often caused by guards or postconditions that depend on "
                f"fields of tool return values — Dafny cannot prove these from "
                f"opaque tool contracts. Simplify guards to avoid checking return "
                f"fields directly, or restructure the plan so values are passed "
                f"through explicitly.\nDafny output (last 1200 chars):\n{raw_snippet}",
                spec="DafnyUnprovable",
                fix=(
                    "Remove or weaken guards/ensures clauses that check specific "
                    "fields of tool return values (e.g. `reservation.status == 'cancelled'`). "
                    "Dafny cannot prove these from opaque {:axiom} tool contracts. "
                    "Trust tool postconditions implicitly and use runtime checks instead."
                ),
            )
        specs_found = list(dict.fromkeys(e.spec for e in errors))
        fixes = list(dict.fromkeys(e.fix for e in errors if e.fix))
        raise VerificationError(
            f"{prefix}:\n" + "\n".join(f"- [{e.spec}] {e.msg}" for e in errors),
            spec=specs_found[0] if len(specs_found) == 1 else ", ".join(specs_found),
            fix="\n".join(fixes) if fixes else None,
        )
    logger.info("Plan verification succeeded (Dafny backend).")


def _run_z3_backend(
    plan: Plan,
    specs: list[Spec],
    prefix: str,
    tool_registry: ToolRegistry | None,
) -> None:
    from soteria.verify.progress import (
        guard_feasible,
        precondition_feasible,
        ensures_hold,
    )

    logger.info("[Verify] Checking guard feasibility and preconditions ...")
    ok, msg = guard_feasible(plan)
    if not ok:
        raise VerificationError(
            f"{prefix}: {msg}",
            spec="GuardFeasibility",
            fix=msg,
        )
    ok, msg = precondition_feasible(plan)
    if not ok:
        raise VerificationError(
            f"{prefix}: {msg}",
            spec="PreconditionFeasibility",
            fix=msg,
        )

    logger.info("[Verify] Checking postconditions ...")
    ok, msg = ensures_hold(plan)
    if not ok:
        raise VerificationError(
            f"{prefix}: {msg}",
            spec="EnsuresPostcondition",
            fix=msg,
        )

    logger.info("[Verify] Checking specification compliance ...")
    if tool_registry is not None:
        coverage_warnings = check_contract_coverage(specs, tool_registry)
        for w in coverage_warnings:
            logger.warning(f"[Contract coverage] {w}")

    verifier = Verifier(plan)
    for s in specs:
        ok, msg, fix_prompt = verifier.check(s)
        if not ok:
            raise VerificationError(
                f"{prefix} against a specification: {msg}",
                spec="Safety",
                fix=fix_prompt,
            )
    verifier.finish()
    logger.info("Plan verification succeeded.")
