"""
Plan representation: G = (S, S₀, A, Γ, T, F)

A plan is the static structure that guides and constrains an agentic system.
States are identified by string labels; each label maps to a symbolic
variable summary (AbsState = dict[str, z3.ExprRef]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict

import z3

from .transition import AbsState, ActionContract, Transition, Val, Var
from loguru import logger
from typing import Any


@dataclass
class Plan:
    """
    G = (S, S₀, A, Γ, T, F)

    states         : All states keyed by label. Each state is a mapping
                     from Var to z3.ExprRef (symbolic variable summary).
    initial_states : Labels of initial states (S₀ ⊆ S).
    actions        : Finite set A of action names.
    contracts      : Γ: A → (Pre × Post). Maps action name to contract.
    transitions    : Finite set T of transitions.
    accepting      : Labels of accepting (final) states (F ⊆ S).
    """

    name: str
    states: dict[str, AbsState]
    path_conditions: dict[str, z3.BoolRef] = field(default_factory=dict, init=False, repr=False)
    concrete_initial_ctx: dict[str, Val]
    initial_states: set[str]
    actions: set[str]
    contracts: dict[str, ActionContract]
    transitions: list[Transition]
    accepting: set[str]
    halting: set[str] = field(default_factory=set)
    tool_registry: 'ToolRegistry | None' = field(default=None)
    plan_registry: 'PlanRegistry | None' = field(default=None)
    input_constraints: dict[Var, z3.BoolRef] = field(default_factory=dict)
    input_names: list[str] = field(default_factory=list)
    typing_ctx: dict[str, dict[str, z3.SortRef]] = field(default_factory=dict)
    sort_ctx: dict[str, z3.SortRef] = field(default_factory=dict)
    output_vars: dict[str, z3.SortRef] = field(default_factory=dict)
    ensures: list[z3.BoolRef] = field(default_factory=list)
    axioms: list[z3.BoolRef] = field(default_factory=list)
    """Specification axioms for axiomatized UFs (seq_fold_left, seq_count,
    seq_indexof) encountered during plan compilation.  Verification solvers
    must assert these for sound reasoning about list HOF expressions."""
    source: str | None = None  # original string of plan
    docstring: str = "" # optional human-readable description of the plan's purpose and behavior
    """User-provided constraints on input variables. Maps Var to a z3 BoolRef
    predicate. When present, populate_value_summaries uses this instead of
    the default equality predicate (v == expr) for initial state variables."""

    # -- internal index, built in __post_init__ --
    _transitions_by_src: dict[str, list[Transition]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _transition_by_dst: dict[str, list[Transition]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _init_exprs: dict[str, AbsState] | None = field(
        default=None, init=False, repr=False,
    )

    def __post_init__(self) -> None:
        self.analyzed = False
        self._transitions_by_src = {}
        for t in self.transitions:
            self._transitions_by_src.setdefault(t.src, []).append(t)
            self._transition_by_dst.setdefault(t.dst, []).append(t)

    # ----------------------------------------------------------------
    # Convenience properties (system.py compatibility)
    # ----------------------------------------------------------------

    @property
    def initial_label(self) -> str:
        """Return the single initial state label. Raises if |S₀| ≠ 1."""
        if len(self.initial_states) != 1:
            raise ValueError(
                f"Expected exactly one initial state, got {len(self.initial_states)}"
            )
        return next(iter(self.initial_states))

    @property
    def initial_context(self) -> dict[str, Val]:
        """Convert the initial state summary to a plain dict[str, Val]."""
        state = self.states[self.initial_label]
        return dict(state)

    # ----------------------------------------------------------------
    # Structural queries (no runtime evaluation)
    # ----------------------------------------------------------------

    def transitions_from(self, label: str) -> list[Transition]:
        """Return all transitions with src == label."""
        return list(self._transitions_by_src.get(label, []))
    
    def transitions_to(self, label: str) -> list[Transition]:
        """Return all transitions with dst == label."""
        return list(self._transition_by_dst.get(label, []))

    def state_vars(self, label: str) -> set[str]:
        """Return dom(q) — the set of variables defined at state *label*."""
        return set(self.states.get(label, {}).keys())
    
    def get_type(self, label: str, var: Var) -> z3.SortRef:
        """Return the z3 sort of a variable at a state.

        Raises :class:`KeyError` if the variable is not in the typing context
        at the given state.
        """
        if label in self.typing_ctx and var.name in self.typing_ctx[label]:
            return self.typing_ctx[label][var.name]
        raise KeyError(f"Type of variable {var} at state {label} is not defined in typing context.")
    
    def analyze(self) -> None:
        if not self.analyzed:
            self.compute_path_conditions()
            self.populate_value_summaries()
            self.analyzed = True
    
    def compute_path_conditions(self, max_iterations: int = 50) -> None:
        """Iteratively compute path conditions for each state until fixpoint.

        Parameters
        ----------
        max_iterations : int
            Safety cap on fixpoint iterations.  For acyclic plans the loop
            converges in O(depth) passes; the cap guards against non-
            termination when Z3 cannot prove equivalence within its timeout.
        """
        from soteria.utils.compile import check_tauto
        self.path_conditions = {
            label: z3.BoolVal(False) for label in self.states
        }
        self.path_conditions[self.initial_label] = z3.BoolVal(True)

        # Detect which states participate in cycles (back-edges in DFS).
        # For DAG states, structural checks suffice for convergence.
        # For cycle states, we fall back to check_tauto.
        _on_cycle: set[str] = set()
        _visited, _stack = set(), set()
        def _dfs(s: str) -> None:
            _visited.add(s); _stack.add(s)
            for t in self.transitions_from(s):
                if t.dst in _stack:
                    _on_cycle.add(t.dst)
                    _on_cycle.add(s)
                elif t.dst not in _visited:
                    _dfs(t.dst)
            _stack.discard(s)
        for s0 in self.initial_states:
            if s0 not in _visited:
                _dfs(s0)

        for _iter in range(max_iterations):
            changed = False
            for label in self.states:
                for t in self.transitions_to(label):
                    src_pc = self.path_conditions[t.src]
                    new_pc = z3.simplify(z3.Or(
                        self.path_conditions[label],
                        z3.And(src_pc, t.guard),
                    ))
                    old_pc = self.path_conditions[label]
                    # Fast: structural identity
                    if new_pc.eq(old_pc):
                        continue
                    # For cycle states: use solver to detect semantic fixpoint
                    if label in _on_cycle:
                        if check_tauto(new_pc == old_pc):
                            continue
                    # PC changed
                    self.path_conditions[label] = new_pc
                    changed = True
            if not changed:
                break
        else:
            logger.warning(
                f"compute_path_conditions did not converge after "
                f"{max_iterations} iterations; path conditions may be "
                f"approximate."
            )
    
    # ----------------------------------------------------------------
    # Symbolic execution
    # ----------------------------------------------------------------

    def populate_value_summaries(self, max_iterations: int = 50) -> None:
        """Iteratively propagate value summaries until fixpoint.

        For each variable at a state:
        - If updated by a transition via action f, its summary is the
          postcondition of f (with contract params bound to the transition's
          argument expressions from the source state).
        - If carried forward unchanged, retains the source state summary.
        - If multiple transitions update the same variable at a state,
          a disjunction of the individual summaries is used.

        Handles cycles by iterating until no state summary changes.
        Initial state summaries are converted to equality predicates
        (v == expr) and serve as boundary conditions in the fixpoint.

        Parameters
        ----------
        max_iterations : int
            Safety cap on fixpoint iterations to prevent non-termination
            when Z3 cannot prove equivalence within its timeout.
        """
        # Step 1: Convert initial state summaries to predicates.
        # For each variable in an initial state:
        #   - If input_constraints has a user-provided constraint, use it.
        #   - Otherwise, generate the default equality predicate (v == expr).
        # Original expressions are saved on first call so that repeated
        # calls are idempotent (we always derive from the originals).
        if self._init_exprs is None:
            self._init_exprs = {
                label: dict(self.states[label])
                for label in self.initial_states
            }

        init_summaries: dict[str, AbsState] = {}
        for label, orig in self._init_exprs.items():
            pred_state: AbsState = {}
            for var, expr in orig.items():
                if var in self.input_constraints:
                    pred_state[var] = self.input_constraints[var]
                else:
                    v = Var.z3_var(var, expr.sort())
                    pred_state[var] = v == expr
            self.states[label] = pred_state
            init_summaries[label] = dict(pred_state)

        # Step 2: Fixpoint iteration
        for _iter in range(max_iterations):
            changed = False
            for label in self.states:
                incoming = self.transitions_to(label)
                if not incoming:
                    continue

                base = init_summaries.get(label, {})
                new_state = self._compute_state_summary(label, incoming, base)
                if not self._state_eq(self.states[label], new_state):
                    self.states[label] = new_state
                    changed = True
            if not changed:
                break
        else:
            logger.warning(
                f"populate_value_summaries did not converge after "
                f"{max_iterations} iterations; proceeding with approximate "
                f"summaries."
            )
        if any(self.typing_ctx[k].keys() != self.states[k].keys() for k in self.typing_ctx.keys()):
            from soteria.utils.exceptions import UnrecoverableError
            logger.error("Typing context variables must match state summary variables for each state after populating value summaries.")
            raise UnrecoverableError("Typing context variables must match state summary variables for each state after populating value summaries.")

    def _compute_state_summary(
        self, label: str, incoming: list[Transition], base: AbsState,
    ) -> AbsState:
        """Compute the value summary for a state from its incoming edges.

        base contains the boundary condition for initial states (equality
        predicates from the initial context). These are always included.
        """
        var_formulas: dict[str, list[z3.ExprRef]] = {}

        # Include boundary conditions from initial state
        for var, pred in base.items():
            var_formulas.setdefault(var, []).append(pred)

        for t in incoming:
            contract = self.contracts.get(t.action) or t.contract
            src_state = self.states.get(t.src, {})

            # Build parameter substitutions from transition args.
            # For foreach transitions, args live in foreach_spec.args_template
            # (t.args is empty); extract non-elem-var Var args for substitution.
            effective_args: tuple = t.args
            if t.foreach_spec is not None:
                effective_args = tuple(
                    a for a in t.foreach_spec.args_template
                    if not (isinstance(a, Var) and a.name == t.foreach_spec.elem_var)
                )

            # Variables updated by δ_τ
            for var, update_expr in t.update.items():
                if contract is not None:
                    # Substitute contract params with the z3 variable
                    # for each Var argument (using the param's sort)
                    subs = []
                    for i, arg in enumerate(effective_args):
                        if i < len(contract.params) and isinstance(arg, Var):
                            subs.append(
                                (contract.params[i],
                                 arg.to_z3(contract.params[i].sort()))
                            )
                    post = contract.post
                    if subs:
                        post = z3.substitute(post, *subs)

                    if update_expr.eq(contract.result):
                        # Simple case: var = result. Substitute result
                        # directly with the state variable.
                        z3_var = Var.z3_var(var, contract.result.sort())
                        post = z3.substitute(
                            post,
                            (contract.result,
                             z3_var),
                        )
                        var_formulas.setdefault(var, []).append(z3.And(post, z3_var == t.result_var()))
                    else:
                        update_bound = z3.substitute(update_expr, (contract.result, t.result_var()))
                        if subs:
                            update_bound = z3.substitute(update_bound, *subs)
                        z3_var = Var.z3_var(var, update_bound.sort())
                        upd = (z3_var == update_bound)
                        if z3.simplify(upd) == z3.BoolVal(False):
                            var_formulas.setdefault(var, []).append(z3.BoolVal(True))
                        else:
                            # Include the contract postcondition alongside the
                            # equality when the post references $__result__
                            # (e.g., multi-output llm_eval: each output var is
                            # a field accessor of $__result__, and the ensures
                            # clause constrains these fields).
                            post_with_result = z3.substitute(post, (contract.result, t.result_var()))
                            if z3.is_true(z3.simplify(post_with_result)):
                                var_formulas.setdefault(var, []).append(z3_var == update_bound)
                            else:
                                var_formulas.setdefault(var, []).append(
                                    z3.And(post_with_result, z3_var == update_bound)
                                )
                else:
                    var_formulas.setdefault(var, []).append(
                        z3.BoolVal(True)
                    )
            # action output — only when we have a contract to derive it from
            if contract is not None:
                action_post = contract.post
                # Substitute contract params with actual args (same as update handling)
                subs = []
                for i, arg in enumerate(effective_args):
                    if i < len(contract.params) and isinstance(arg, Var):
                        subs.append(
                            (contract.params[i],
                             arg.to_z3(contract.params[i].sort()))
                        )
                if subs:
                    action_post = z3.substitute(action_post, *subs)
                var_formulas.setdefault(t.result_var_name(), []).append(
                    z3.substitute(action_post, (contract.result, t.result_var()))
                )
            # Carried-forward variables (in source but not updated)
            for var, summary in src_state.items():
                if var not in t.update:
                    var_formulas.setdefault(var, []).append(summary)

        # Combine: single formula kept as-is, multiple → disjunction
        new_state: AbsState = {}
        for var, formulas in var_formulas.items():
            # Deduplicate structurally identical z3 expressions
            unique: list[z3.ExprRef] = []
            seen_ids: set[int] = set()
            for f in formulas:
                fid = f.get_id()
                if fid not in seen_ids:
                    seen_ids.add(fid)
                    unique.append(f)

            if len(unique) == 1:
                new_state[var] = unique[0]
            else:
                # All must be BoolRef for disjunction
                new_state[var] = z3.simplify(z3.Or(*unique))

        return new_state

    @staticmethod
    def _state_eq(s1: AbsState, s2: AbsState) -> bool:
        """Check if two state summaries are equal.

        Uses Z3 structural identity (``eq``) as a fast path.  When any
        variables differ structurally, batches all mismatches into a
        single ``check_tauto`` call to avoid O(v) solver invocations
        per fixpoint iteration.
        """
        from soteria.utils.compile import check_tauto
        if s1.keys() != s2.keys():
            return False
        mismatches = [v for v in s1 if not s1[v].eq(s2[v])]
        if not mismatches:
            return True
        # Single solver call for all mismatched variables
        return check_tauto(z3.And(*(s1[v] == s2[v] for v in mismatches)))

    @staticmethod
    def parse_from(plan_str: str, tool_registry, plan_registry, is_builtin: bool = False, dsl_source: str = "") -> dict[str, Plan]:
        """Parse Python-style plan source into compiled Plans."""
        from soteria.utils.compile import compile_plans
        from soteria.utils.py_parser import parse_plans_py
        plan_def = parse_plans_py(plan_str)
        return compile_plans(plan_def, tool_registry, plan_registry, is_built_in=is_builtin, dsl_source=dsl_source or plan_str)

    @staticmethod
    def _parse_legacy_dsl_for_tests(plan_str: str, tool_registry, plan_registry, is_builtin: bool = False, dsl_source: str = "") -> dict[str, Plan]:
        """Legacy brace-DSL parser. For internal test use only.

        The brace-based DSL is deprecated in favor of Python syntax. This
        method remains so legacy test fixtures can keep working during the
        migration. New code must use :meth:`parse_from`.
        """
        from soteria.utils.compile import compile_plans, parse_plans
        plan_def = parse_plans(plan_str)
        return compile_plans(plan_def, tool_registry, plan_registry, is_built_in=is_builtin, dsl_source=dsl_source or plan_str)

