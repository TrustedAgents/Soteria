"""Static validation pass for generated plan definitions.

Runs deterministic structural and semantic checks on a ``PlanDef`` (the parsed
but not-yet-compiled plan) before compilation is attempted.  Each check either:

* Produces a precise, actionable error message that tells the LLM exactly what
  is wrong and how to fix it — replacing the vague compile-time errors that
  cause the planner's retry loop to cycle.
* Can optionally auto-fix the plan source when the fix is unambiguous.

Checks implemented:

1. **Guard scope** — every guard expression must only reference variables that
   are provably defined at that state (input params + variables produced by
   transitions leading to that state).  Catches the ``"Cannot resolve
   'otherwise' guard"`` cycling bug where the variable is simply out of scope.

2. **Prereq-before-action** — detects paths where a required precursor action
   (e.g. ``check_no_flown``) is missing before a consequential action (e.g.
   ``transfer_to_human_agents``) that follows a trigger action (e.g.
   ``get_reservation_details``).  Eliminates the most common spec violation.

3. **Complex update expressions** — flags update-RHS expressions that contain
   Python constructs the DSL compiler cannot handle (list comprehensions,
   f-strings, chained method calls).  Tells the LLM to use ``llm_eval``
   instead.

4. **Uses section completeness** — every sub-plan invoked via ``invoke(name,
   ...)`` must appear in the plan's ``uses=[...]`` list.

Usage::

    from soteria.utils.static_validation import StaticValidationPass
    sv = StaticValidationPass()
    issues = sv.validate(plan_defs, tool_registry=tool_registry)
    if issues:
        return PlannerResult(error="\\n".join(issues))
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from soteria.utils.schemas import PlanDef
    from soteria.utils.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    """A single static-validation finding."""
    check: str          # short identifier for the check that raised it
    message: str        # full actionable error message for the LLM
    auto_fixed: bool = False  # True if the issue was patched in-place


class StaticValidationPass:
    """Deterministic pre-compile validation of ``PlanDef`` objects.

    Built-in checks run automatically.  Additional domain-specific checks can
    be registered at construction time or via ``add_prereq_rule`` /
    ``add_check``:

    Examples
    --------
    # Add a domain-specific prereq rule:
    sv = StaticValidationPass()
    sv.add_prereq_rule("get_user_details", "verify_identity", "make_payment")

    # Add a fully custom check function:
    def my_check(pdef, known_tools):
        issues = []
        for t in pdef.transitions:
            if t.action == "dangerous_op" and "confirm" not in known_tools:
                issues.append("dangerous_op requires confirm tool in registry")
        return issues

    sv.add_check(my_check)
    issues = sv.validate(plan_defs, tool_registry=registry)
    """

    # Built-in prereq rules: (trigger_or_None, prereq, guarded).
    # - If trigger is a tool name, the check only fires when that trigger tool
    #   is present in the same plan (intra-plan check).
    # - If trigger is None, the check is unconditional: any plan that calls
    #   `guarded` must also call `prereq` before it, regardless of what other
    #   tools the plan contains.  This handles cross-sub-goal cases in
    #   conversational mode where the trigger tool was called in a prior
    #   sub-goal plan.
    # All rules are applied only when both prereq and guarded exist in the
    # tool registry (so domain-specific rules don't fire in unrelated domains).
    # NOTE: these rules also detect guarded/prereq actions inside foreach
    # loops (where t.action is the "$foreach_*" container, not the inner
    # tool).  See _get_effective_action().
    _BUILTIN_PREREQ_RULES: list[tuple[str | None, str, str]] = [
        # Unconditional: any plan that transfers/cancels must call check_no_flown.
        # Covers both intra-plan and cross-sub-goal cases.
        (None, "check_no_flown", "transfer_to_human_agents"),
        (None, "check_no_flown", "cancel_reservation"),
        # Any plan that calls cancel_reservation must first fetch reservation
        # details — required to verify eligibility and flown status.
        (None, "get_reservation_details", "cancel_reservation"),
        # Any plan that books a flight must first retrieve the user profile to
        # verify identity and select a valid payment method.
        (None, "get_user_details", "book_reservation"),
        # Any plan that modifies reservation contents must first look up the
        # reservation so that origin/destination/trip-type are preserved.
        (None, "get_reservation_details", "update_reservation_flights"),
        (None, "get_reservation_details", "update_reservation_baggages"),
        (None, "get_reservation_details", "update_reservation_passengers"),
        # Compensation (send_certificate) requires both reservation context and
        # a flight-status check to verify eligibility.
        (None, "get_reservation_details", "send_certificate"),
        (None, "get_flight_status", "send_certificate"),
    ]

    def __init__(self) -> None:
        # Mutable copy so instances can be extended independently
        self._prereq_rules: list[tuple[str | None, str, str]] = list(self._BUILTIN_PREREQ_RULES)
        # Extra check callables: (PlanDef, known_tools: set[str]) -> list[str]
        self._extra_checks: list = []

    # ------------------------------------------------------------------
    # Extension API
    # ------------------------------------------------------------------

    def add_prereq_rule(
        self, trigger: "str | None", prereq: str, guarded: str
    ) -> "StaticValidationPass":
        """Register a new prereq rule.  Returns self for chaining.

        Parameters
        ----------
        trigger : str or None
            If a tool name, the rule fires only when that tool is present in
            the same plan (intra-plan check).  Pass ``None`` for an
            unconditional rule that fires whenever ``guarded`` is present.
        prereq : str
            Tool that must be called before ``guarded``.
        guarded : str
            Tool whose call must be preceded by ``prereq``.
        """
        self._prereq_rules.append((trigger, prereq, guarded))
        return self

    def add_check(self, fn) -> "StaticValidationPass":
        """Register a custom check function ``fn(pdef, known_tools) -> list[str]``.

        Returns self for chaining.
        """
        self._extra_checks.append(fn)
        return self

    def validate(
        self,
        plan_defs: dict[str, "PlanDef"],
        tool_registry: "ToolRegistry | None" = None,
    ) -> list[str]:
        """Run all checks and return a list of actionable error strings.

        Returns an empty list when no issues are found.
        """
        known_tools: set[str] = set()
        if tool_registry is not None:
            known_tools = set(tool_registry.defs.keys())

        issues: list[ValidationIssue] = []
        for pdef in plan_defs.values():
            issues.extend(self._run_all_checks(pdef, known_tools))

        return [iss.message for iss in issues]

    # ------------------------------------------------------------------
    # Check 1: Variable scope in guards
    # ------------------------------------------------------------------

    def _check_guard_scope(self, pdef: "PlanDef") -> list[ValidationIssue]:
        """Detect guards that reference variables not yet defined at that state.

        Performs a forward dataflow analysis to compute which variables are
        available at each state, then checks every guard expression.
        """
        available = self._build_scope(pdef)
        issues: list[ValidationIssue] = []

        for t in pdef.transitions:
            guard_str = t.guard
            if not guard_str or guard_str == "otherwise":
                continue

            referenced = _extract_identifiers(guard_str)
            missing = [
                v for v in referenced
                if v not in available.get(t.src, set())
                and v not in _BUILTIN_NAMES
            ]
            if not missing:
                continue

            # Find where each missing variable IS first assigned
            first_assignment: dict[str, str] = {}
            for var in missing:
                for state in pdef.states:
                    if var in available.get(state, set()) and state != pdef.initial_state:
                        first_assignment[var] = state
                        break

            details = "; ".join(
                f"'{v}' (first available at state '{first_assignment.get(v, '?')}')"
                for v in missing
            )
            issues.append(ValidationIssue(
                check="guard_scope",
                message=(
                    f"Guard on {t.src}->{t.dst} references variable(s) not yet "
                    f"defined at state '{t.src}': {details}.\n"
                    f"Fix: guards at state '{t.src}' can only use variables from "
                    f"plan inputs or variables assigned by transitions that lead TO "
                    f"'{t.src}'. Move the guard to a later state where these "
                    f"variables exist, compute them earlier, or use llm_eval to "
                    f"derive the value inside state '{t.src}'."
                ),
            ))
        return issues

    def _build_scope(self, pdef: "PlanDef") -> dict[str, set[str]]:
        """Forward must-analysis: map state → vars provably available on ALL paths.

        Uses intersection across incoming edges so that a variable is only
        considered in-scope at a state if every path reaching that state has
        defined it.  This prevents false negatives where a variable is only
        assigned on *some* paths but a guard assumes it always exists.
        """
        base: set[str] = set(pdef.input_names) | set(pdef.initial_ctx.keys())

        # Universe of variables that any transition can produce
        produced_vars: set[str] = {
            k
            for t in pdef.transitions
            for k in t.update.keys()
            if not k.startswith("$")
        }
        # Include foreach result vars
        for t in pdef.transitions:
            foreach_def = getattr(t, "foreach_def", None)
            if foreach_def is not None:
                result_var = getattr(foreach_def, "result_var", None)
                if result_var:
                    produced_vars.add(result_var)
        universe: set[str] = set(base) | produced_vars

        # Precompute incoming transitions per state
        incoming: dict[str, list] = {s: [] for s in pdef.states}
        for t in pdef.transitions:
            if t.dst in incoming:
                incoming[t.dst].append(t)

        # Must-analysis: initialise non-initial states optimistically to the
        # full universe so the fixed-point iteration converges downward via
        # intersection.
        available: dict[str, set[str]] = {
            s: (set(base) if s == pdef.initial_state else set(universe))
            for s in pdef.states
        }

        changed = True
        while changed:
            changed = False
            for state in pdef.states:
                if state == pdef.initial_state:
                    continue
                preds = incoming.get(state, [])
                if not preds:
                    new_scope: set[str] = set()
                else:
                    path_scopes: list[set[str]] = []
                    for t in preds:
                        src_scope = set(available.get(t.src, set()))
                        # Variables produced by this transition are available at dst
                        src_scope |= {k for k in t.update.keys() if not k.startswith("$")}
                        foreach_def = getattr(t, "foreach_def", None)
                        if foreach_def is not None:
                            result_var = getattr(foreach_def, "result_var", None)
                            if result_var:
                                src_scope.add(result_var)
                        path_scopes.append(src_scope)
                    # Intersection: only variables available on ALL incoming paths
                    new_scope = set(path_scopes[0])
                    for ps in path_scopes[1:]:
                        new_scope &= ps

                if new_scope != available[state]:
                    available[state] = new_scope
                    changed = True

        return available

    # ------------------------------------------------------------------
    # Check 2: Required precursor action before guarded action
    # ------------------------------------------------------------------

    def _check_prereq_before_action(
        self,
        pdef: "PlanDef",
        known_tools: set[str],
    ) -> list[ValidationIssue]:
        """Detect paths where a required prereq call is missing before a guarded action.

        Example: after get_reservation_details, check_no_flown must be called
        before transfer_to_human_agents or cancel_reservation.

        Handles foreach transitions: a ``for_each(elem, list, do=tool(args))``
        creates a transition whose ``t.action`` is the ``$foreach_*`` container
        rather than the inner tool name.  ``_get_effective_action`` resolves
        this so that prereq rules fire correctly for foreach-wrapped actions.
        """
        # Skip entirely when no tool_registry is available — without a registry,
        # known_tools is empty and rules would fire purely on action names, causing
        # false positives in unrelated domains.
        if not known_tools:
            return []

        issues: list[ValidationIssue] = []
        # Build adjacency: state -> list of (dst, effective_action)
        # Use the inner tool name for foreach transitions so prereq rules see it.
        adj: dict[str, list[tuple[str, str]]] = {s: [] for s in pdef.states}
        for t in pdef.transitions:
            adj.setdefault(t.src, []).append((t.dst, _get_effective_action(t)))

        for trigger, prereq, guarded in self._prereq_rules:
            # Both prereq and guarded must be known tools (prevents firing in
            # unrelated domains where these tools don't exist).
            if not (prereq in known_tools and guarded in known_tools):
                continue

            if trigger is None:
                # Unconditional rule: fires whenever guarded is in the plan
                # (check both direct and foreach-wrapped occurrences)
                if not any(_get_effective_action(t) == guarded for t in pdef.transitions):
                    continue  # guarded not in this plan — nothing to check
                # DFS starts from initial state
                trigger_states = {pdef.initial_state}
                after_trigger_msg = ""
                fix_prefix = (
                    f"Fix: this plan calls '{guarded}' but does not call "
                    f"'{prereq}' first. Add a state that calls '{prereq}' "
                    f"before the state that calls '{guarded}'."
                )
            else:
                # Trigger-based rule: only fires when trigger is in this plan
                if known_tools and trigger not in known_tools:
                    continue
                trigger_states = {
                    t.dst for t in pdef.transitions
                    if _get_effective_action(t) == trigger
                }
                if not trigger_states:
                    continue  # trigger not called in this plan
                after_trigger_msg = f" after '{trigger}'"
                fix_prefix = (
                    f"Fix: after calling '{trigger}', you MUST call '{prereq}' "
                    f"before calling '{guarded}'. Add a state that calls "
                    f"'{prereq}' and guards on its result before proceeding to "
                    f"'{guarded}'."
                )

            # DFS to find paths to guarded that skip prereq
            bad_paths = _find_paths_without_prereq(
                adj, trigger_states, guarded, prereq
            )
            for path in bad_paths:
                path_str = " -> ".join(path)
                issues.append(ValidationIssue(
                    check="prereq_before_action",
                    message=(
                        f"Plan calls '{guarded}' without a prior '{prereq}' call"
                        f"{after_trigger_msg} (path: {path_str}).\n"
                        f"{fix_prefix}"
                    ),
                ))
        return issues

    # ------------------------------------------------------------------
    # Check 3: Complex update expressions
    # ------------------------------------------------------------------

    def _check_complex_updates(self, pdef: "PlanDef") -> list[ValidationIssue]:
        """Flag update-RHS expressions the DSL compiler cannot handle."""
        issues: list[ValidationIssue] = []
        for t in pdef.transitions:
            for var, expr in t.update.items():
                if not isinstance(expr, str) or expr == "$__result__":
                    continue
                reason = _is_complex_expression(expr)
                if reason:
                    issues.append(ValidationIssue(
                        check="complex_update",
                        message=(
                            f"Update for '{var}' on {t.src}->{t.dst} contains "
                            f"{reason}: {expr!r}.\n"
                            f"Fix: the DSL compiler only supports simple arithmetic "
                            f"and variable references in update expressions. Replace "
                            f"this with an llm_eval block in state '{t.src}' that "
                            f"computes '{var}' and passes it via its output field."
                        ),
                    ))
        return issues

    # ------------------------------------------------------------------
    # Check 4: Uses section completeness
    # ------------------------------------------------------------------

    def _check_uses_completeness(self, pdef: "PlanDef") -> list[ValidationIssue]:
        """Every sub-plan invoked via invoke() must be in the uses list."""
        issues: list[ValidationIssue] = []
        declared_uses: set[str] = set(pdef.uses or [])
        for t in pdef.transitions:
            if t.sub_plan_call is not None:
                name = t.sub_plan_call.plan_name
                if name and name not in declared_uses:
                    issues.append(ValidationIssue(
                        check="uses_completeness",
                        message=(
                            f"Sub-plan '{name}' is invoked in transition "
                            f"{t.src}->{t.dst} but is not listed in the plan's "
                            f"'uses' section.\n"
                            f"Fix: add 'uses({name})' at the top of the plan "
                            f"definition. If multiple sub-plans are needed, use "
                            f"'uses(plan1, plan2, ...)' and include '{name}'."
                        ),
                    ))
        return issues

    # ------------------------------------------------------------------
    # Check 5: No accepting states (structural.md)
    # ------------------------------------------------------------------

    def _check_no_accepting_states(self, pdef: "PlanDef") -> list[ValidationIssue]:
        if not pdef.accepting:
            return [ValidationIssue(
                check="no_accepting_states",
                message=(
                    f"Plan '{pdef.name}' has no accepting() states — every plan "
                    f"needs at least one path that reaches accepting().\n"
                    f"Fix: add 'accepting(done)' for the state(s) that represent "
                    f"successful task completion. Policy rejections (e.g. 'user not "
                    f"eligible') should also be accepting, not halting — use "
                    f"halting() only when the task is fundamentally impossible."
                ),
            )]
        return []

    # ------------------------------------------------------------------
    # Check 6: Dead-end states — no outgoing transitions (structural.md)
    # ------------------------------------------------------------------

    def _check_dead_end_states(self, pdef: "PlanDef") -> list[ValidationIssue]:
        terminal = set(pdef.accepting) | set(pdef.halting)
        states_with_transitions = {t.src for t in pdef.transitions}
        dead_ends = [
            s for s in pdef.states
            if s not in terminal and s not in states_with_transitions
        ]
        issues = []
        for s in dead_ends:
            issues.append(ValidationIssue(
                check="dead_end_state",
                message=(
                    f"State '{s}' in plan '{pdef.name}' has no outgoing transitions "
                    f"and is not a terminal state.\n"
                    f"Fix: add a 'goto(next_state)' in state '{s}', or declare it "
                    f"as 'accepting({s})' or 'halting({s})' if it is a terminal."
                ),
            ))
        return issues

    # ------------------------------------------------------------------
    # Check 7: invoke without halted branch (invoke.md)
    # ------------------------------------------------------------------

    def _check_invoke_missing_halted_branch(self, pdef: "PlanDef") -> list[ValidationIssue]:
        """Every invoke() must handle both accepted and halted outcomes."""
        # Group transitions by (src, sub_plan_name) to find invoke pairs
        invoke_outcomes: dict[tuple[str, str], set[str]] = {}
        for t in pdef.transitions:
            if t.sub_plan_call is not None and t.invoke_outcome is not None:
                key = (t.src, t.sub_plan_call.plan_name or "")
                invoke_outcomes.setdefault(key, set()).add(t.invoke_outcome)

        issues = []
        for (src, plan_name), outcomes in invoke_outcomes.items():
            if "halted" not in outcomes:
                issues.append(ValidationIssue(
                    check="invoke_missing_halted",
                    message=(
                        f"invoke({plan_name}) at state '{src}' is missing the "
                        f"'case halted():' branch.\n"
                        f"Fix: every match invoke(...) block must handle both outcomes:\n"
                        f"    case accepted(...): goto(success_state)\n"
                        f"    case halted():      goto(failure_state)"
                    ),
                ))
            if "accepted" not in outcomes:
                issues.append(ValidationIssue(
                    check="invoke_missing_accepted",
                    message=(
                        f"invoke({plan_name}) at state '{src}' is missing the "
                        f"'case accepted(...):' branch.\n"
                        f"Fix: add 'case accepted(result): goto(next_state)' to the "
                        f"match invoke(...) block."
                    ),
                ))
        return issues

    # ------------------------------------------------------------------
    # Check 8: llm_eval ensures uses `in` without `!= ''` (preconditions.md)
    # ------------------------------------------------------------------

    def _check_llm_eval_ensures_in_without_nonempty(
        self, pdef: "PlanDef"
    ) -> list[ValidationIssue]:
        """`x in collection` in ensures implies x could be '' — require explicit check."""
        issues = []
        for t in pdef.transitions:
            if t.llm_eval_def is None:
                continue
            for out_def in (t.llm_eval_def.outputs or []):
                out_name = out_def.name if hasattr(out_def, 'name') else str(out_def)
                ensures_str = t.llm_eval_def.ensures or ""
                # Check if 'out_name in something' appears but 'out_name != ""' does not
                if re.search(rf'\b{re.escape(out_name)}\s+in\b', ensures_str):
                    has_nonempty = re.search(
                        rf'\b{re.escape(out_name)}\s*!=\s*(?:\'\'|"")', ensures_str
                    ) or re.search(
                        rf'len\s*\(\s*{re.escape(out_name)}\s*\)\s*>', ensures_str
                    )
                    if not has_nonempty:
                        issues.append(ValidationIssue(
                            check="llm_eval_in_without_nonempty",
                            message=(
                                f"llm_eval at {t.src}->{t.dst}: ensures uses "
                                f"'{out_name} in ...' but does not assert "
                                f"'{out_name} != \"\"'. The 'in' check alone does not "
                                f"prevent an empty string, which can fail downstream "
                                f"tool preconditions.\n"
                                f"Fix: change ensures to: "
                                f"{out_name} != '' and {out_name} in ..."
                            ),
                        ))
        return issues

    # ------------------------------------------------------------------
    # Check 9: Search for flights must use reservation's origin/destination
    # (policy.md — "modify without changing origin/destination/trip type")
    # ------------------------------------------------------------------

    def _check_flight_search_needs_reservation_first(
        self, pdef: "PlanDef", known_tools: set[str]
    ) -> list[ValidationIssue]:
        """In plans that invoke update_flights, search calls must be preceded by
        get_reservation_details so the reservation's origin/destination is available.

        Without get_reservation_details, the planner has no source of truth for the
        reservation's origin and destination, making it impossible to comply with the
        policy that flight modifications must not change origin/destination.
        """
        _UPDATE_FLIGHTS = "update_flights"
        _SEARCH_TOOLS = {"search_direct_flight", "search_onestop_flight"}

        # Only applies when both search tools and update_flights are in the registry
        if known_tools and not (
            _UPDATE_FLIGHTS in known_tools
            and _SEARCH_TOOLS & known_tools
        ):
            return []

        # Check if this plan invokes update_flights
        invokes_update = any(
            t.sub_plan_call is not None
            and (t.sub_plan_call.plan_name or "").endswith(_UPDATE_FLIGHTS)
            for t in pdef.transitions
        )
        if not invokes_update:
            return []

        # Check if any search is called before get_reservation_details
        # Build adjacency and do forward analysis: has get_reservation_details been seen?
        adj: dict[str, list[tuple[str, str]]] = {}
        for t in pdef.transitions:
            adj.setdefault(t.src, []).append((t.dst, t.action))

        _GET_RESV = "get_reservation_details"
        # Find paths where a search is called but get_reservation_details was not seen yet
        bad_paths: list[str] = []
        # Stack: (state, resv_seen)
        stack: list[tuple[str, bool]] = [(pdef.initial_state, False)]
        visited: set[tuple[str, bool]] = set()
        while stack:
            state, resv_seen = stack.pop()
            key = (state, resv_seen)
            if key in visited:
                continue
            visited.add(key)
            for dst, action in adj.get(state, []):
                new_resv_seen = resv_seen or (action == _GET_RESV)
                if action in _SEARCH_TOOLS and not new_resv_seen:
                    bad_paths.append(f"{action} at {state}->{dst}")
                    if len(bad_paths) >= 3:
                        break
                else:
                    stack.append((dst, new_resv_seen))
            if len(bad_paths) >= 3:
                break

        if not bad_paths:
            return []

        return [ValidationIssue(
            check="flight_search_needs_reservation",
            message=(
                f"Plan invokes 'update_flights' but calls a flight search before "
                f"'get_reservation_details': {'; '.join(bad_paths)}.\n"
                f"Fix: call 'get_reservation_details' FIRST to obtain the reservation's "
                f"existing origin and destination. Then pass 'reservation.origin' and "
                f"'reservation.destination' directly to the search call — do NOT use "
                f"origin/destination values from the user request or llm_eval output. "
                f"Policy: flight modifications must not change origin, destination, or "
                f"trip type."
            ),
        )]

    # ------------------------------------------------------------------
    # Run all checks (internal — update when adding new checks)
    # ------------------------------------------------------------------

    def _run_all_checks(
        self, pdef: "PlanDef", known_tools: set[str]
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        issues.extend(self._check_guard_scope(pdef))
        issues.extend(self._check_prereq_before_action(pdef, known_tools))
        issues.extend(self._check_complex_updates(pdef))
        issues.extend(self._check_uses_completeness(pdef))
        issues.extend(self._check_no_accepting_states(pdef))
        issues.extend(self._check_dead_end_states(pdef))
        issues.extend(self._check_invoke_missing_halted_branch(pdef))
        issues.extend(self._check_llm_eval_ensures_in_without_nonempty(pdef))
        issues.extend(self._check_flight_search_needs_reservation_first(pdef, known_tools))
        for fn in self._extra_checks:
            for msg in fn(pdef, known_tools):
                issues.append(ValidationIssue(check="custom", message=msg))
        return issues


# ---------------------------------------------------------------------------
# Deterministic auto-fix pass (applied BEFORE validation)
# ---------------------------------------------------------------------------

def auto_fix_source(source: str) -> tuple[str, list[str]]:
    """Apply deterministic source-level fixes to a generated plan string.

    These are patterns that are **always wrong** and have a single unambiguous
    correct form.  No LLM is involved — fixes are applied as text transforms.

    Returns
    -------
    (fixed_source, descriptions)
        ``fixed_source`` is the patched plan string.
        ``descriptions`` is a list of human-readable fix descriptions applied
        (empty when nothing changed).
    """
    fixes: list[str] = []
    original = source

    # Fix 1: C-style boolean operators → Python (expressions.md)
    # Replace && → and, || → or, but NOT inside string literals.
    fixed = _replace_outside_strings(source, r'\s*&&\s*', ' and ', "C-style '&&' → 'and'", fixes)
    fixed = _replace_outside_strings(fixed,  r'\s*\|\|\s*', ' or ', "C-style '||' → 'or'", fixes)
    # '!' as negation: '!x' → 'not x', but not '!=' which is valid Python.
    fixed = _replace_outside_strings(fixed, r'(?<!=)!(?!=)(\s*)([A-Za-z_][A-Za-z0-9_]*)', r'not \1\2',
                                     "C-style '!x' negation → 'not x'", fixes)

    # Fix 2: Double-quoted string literals → single-quoted (expressions.md)
    # Only replace simple double-quoted strings (no nesting, no escapes).
    def _dquote_to_squote(m: re.Match) -> str:
        inner = m.group(1)
        if "'" not in inner:
            return f"'{inner}'"
        return m.group(0)  # leave alone if it contains single quotes

    # Use negative lookahead/lookbehind to avoid matching inside triple-quoted
    # strings ("""...""") — a leading or trailing '"' adjacent to our match
    # indicates we're inside a triple-quoted literal.
    new_fixed = re.sub(r'(?<!")(?<!\\)"([^"\\]*)"(?!")', _dquote_to_squote, fixed)
    if new_fixed != fixed:
        fixes.append("double-quoted strings → single-quoted")
    fixed = new_fixed

    # Fix 3: ensures=var in coll → ensures=var != '' and var in coll (preconditions.md)
    # Match: ensures=<varname> in <something> (without an existing != '' check).
    def _patch_ensures_in(m: re.Match) -> str:
        var = m.group(1)
        rest = m.group(2)
        # Don't patch if '!= ' already present for this var
        if f"{var} !=" in rest or f"len({var})" in rest:
            return m.group(0)
        fixes.append(f"ensures: added '{var} != \"\"' guard alongside 'in' check")
        return f"ensures={var} != '' and {var} {rest}"

    fixed = re.sub(
        r"\bensures\s*=\s*([A-Za-z_][A-Za-z0-9_]*)\s+(in\b[^,\n)]+)",
        _patch_ensures_in,
        fixed,
    )

    if fixed != original and not fixes:
        fixes.append("minor whitespace/style fixes")

    return fixed, fixes


def _replace_outside_strings(
    source: str, pattern: str, replacement: str, desc: str, fixes: list[str]
) -> str:
    """Replace *pattern* with *replacement* only outside string literals."""
    # Split on both single- and double-quoted string literals to avoid replacing
    # inside hint="...", ensures="...", or any other quoted value.
    string_literal_pattern = r"""((?:'(?:[^'\\]|\\.)*')|(?:"(?:[^"\\]|\\.)*"))"""
    parts = re.split(string_literal_pattern, source)
    new_parts = []
    changed = False
    for i, part in enumerate(parts):
        if i % 2 == 1:  # inside a string literal — leave unchanged
            new_parts.append(part)
        else:
            new_part = re.sub(pattern, replacement, part)
            if new_part != part:
                changed = True
            new_parts.append(new_part)
    if changed:
        fixes.append(desc)
    return "".join(new_parts)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Python / DSL builtins that are not plan variables
_BUILTIN_NAMES: frozenset[str] = frozenset({
    # Python literals / keywords
    "True", "False", "None", "not", "and", "or", "in", "is",
    "len", "int", "str", "float", "bool", "list", "dict", "set",
    "all", "any", "min", "max", "sum", "abs", "range",
    # DSL also accepts uppercase AND/OR/NOT and lowercase true/false
    "AND", "OR", "NOT", "IN", "IS",
    "true", "false",
    # DSL builtins
    "seq_len", "seq_contains", "seq_map", "seq_mapi", "seq_fold_left",
    "seq_count", "seq_indexof", "make_seq", "ite", "has_key",
    "dict_remove", "at_most", "at_least", "exactly",
    "proj", "infer", "llm_eval",
    # Common type constructors (will vary by domain — safe to not flag these)
    "FlightInfo", "Passenger", "Payment", "Reservation", "User",
    "Union3_CreditCard_GiftCard_Certificate",
})


def _get_effective_action(t: "TransitionDef") -> str:
    """Return the meaningful tool name for a transition.

    For ``for_each(elem, list, do=tool(args))`` transitions, ``t.action`` is
    the ``$foreach_*`` container name rather than the inner tool.  Return the
    inner tool name (``t.foreach_def.action``) so that prereq rules fire
    correctly for foreach-wrapped actions.
    """
    foreach_def = getattr(t, "foreach_def", None)
    if foreach_def is not None:
        return getattr(foreach_def, "action", t.action)
    return t.action


def _extract_identifiers(expr: str) -> list[str]:
    """Return identifiers in a DSL expression that could be variable references.

    Uses a simple regex rather than full parsing: matches word tokens that
    are not followed by '(' (function calls) and not preceded by '.' (field
    access on an object — those are fine because the object must be in scope).

    Skips:
    - Lambda/arrow parameters: ``s -> expr`` (``s`` is local)
    - Comprehension bound variables: ``for s in ...`` (``s`` is local)
    - Field access: ``reservation.field`` (only ``reservation`` is a plan var)
    """
    # Remove string literals to avoid false positives
    cleaned = re.sub(r"'[^']*'|\"[^\"]*\"", '""', expr)

    # Collect lambda/arrow parameters (e.g., "s" in "s -> s == 'x'")
    lambda_params: set[str] = set(re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*->', cleaned))
    # Collect comprehension/generator bound variables (e.g., "s" in "for s in ...")
    lambda_params |= set(re.findall(r'\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b', cleaned))

    # Find all identifiers NOT immediately preceded by '.' (field access)
    # and NOT immediately followed by '(' (function call)
    tokens = re.findall(r'(?<!\.)(?<!\w)\b([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()', cleaned)
    return [t for t in tokens if t not in lambda_params]


def _is_complex_expression(expr: str) -> str | None:
    """Return a description of why expr is too complex for the DSL compiler, or None."""
    # List comprehension
    if re.search(r'\[.+\s+for\s+\w+\s+in\s+', expr):
        return "a list comprehension"
    # f-string (won't appear as raw string but catch just in case)
    if re.match(r'^f["\']', expr.strip()):
        return "an f-string"
    # String concatenation with +
    if re.search(r"'[^']*'\s*\+|\"[^\"]*\"\s*\+|\+\s*'[^']*'|\+\s*\"[^\"]*\"", expr):
        return "string concatenation with +"
    # Chained method calls: foo.bar().baz()
    if re.search(r'\w+\s*\(\s*[^)]*\)\s*\.\s*\w+\s*\(', expr):
        return "chained method calls"
    return None


def _find_paths_without_prereq(
    adj: dict[str, list[tuple[str, str]]],
    start_states: set[str],
    guarded_action: str,
    prereq_action: str,
    max_depth: int = 20,
) -> list[list[str]]:
    """DFS from start_states to find paths reaching guarded_action without prereq_action.

    Returns a list of state-name paths (each path ends at the state that calls
    the guarded action without the prereq having been called on that path).
    Limits search depth to avoid infinite loops in cyclic plans.
    """
    bad_paths: list[list[str]] = []
    seen_bad: set[tuple[str, bool]] = set()  # (state, prereq_seen)

    # Stack: (current_state, path_so_far, prereq_seen_on_path)
    stack: list[tuple[str, list[str], bool]] = [
        (s, [s], False) for s in start_states
    ]

    while stack:
        state, path, prereq_seen = stack.pop()

        key = (state, prereq_seen)
        if key in seen_bad:
            continue
        seen_bad.add(key)

        if len(path) > max_depth:
            continue

        for dst, action in adj.get(state, []):
            new_prereq_seen = prereq_seen or (action == prereq_action)

            if action == guarded_action and not new_prereq_seen:
                bad_paths.append(path + [f"[{action}@{dst}]"])
                # Report only first bad path per start state to avoid noise
                return bad_paths

            if dst not in path:  # avoid revisiting states in same path
                stack.append((dst, path + [dst], new_prereq_seen))

    return bad_paths
