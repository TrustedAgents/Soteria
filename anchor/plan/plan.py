"""
Plan representation: G = (S, S₀, A, Γ, T, F)

A plan is the static structure that guides and constrains an agentic system.
States are identified by string labels; each label maps to a symbolic
variable summary (State = dict[Var, z3.ExprRef]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict

import z3

from .transition import ActionContract, State, Transition, Val, Var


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

    states: dict[str, State]
    state_sym_vars: dict[str, State] = field(default_factory=defaultdict, init=False, repr=False)
    path_conditions: dict[str, z3.BoolRef] = field(default_factory=dict, init=False, repr=False)
    concrete_initial_ctx: dict[str, Val]
    initial_states: set[str]
    actions: set[str]
    contracts: dict[str, ActionContract]
    transitions: list[Transition]
    accepting: set[str]
    input_constraints: dict[Var, z3.BoolRef] = field(default_factory=dict)
    typing_ctx: dict[str, dict[str, z3.SortRef]] = field(default_factory=dict)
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
    _init_exprs: dict[str, dict[Var, z3.ExprRef]] | None = field(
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
        return {v.name: val for v, val in state.items()}

    # ----------------------------------------------------------------
    # Structural queries (no runtime evaluation)
    # ----------------------------------------------------------------

    def transitions_from(self, label: str) -> list[Transition]:
        """Return all transitions with src == label."""
        return list(self._transitions_by_src.get(label, []))
    
    def transitions_to(self, label: str) -> list[Transition]:
        """Return all transitions with dst == label."""
        return list(self._transition_by_dst.get(label, []))

    def state_vars(self, label: str) -> set[Var]:
        """Return dom(q) — the set of variables defined at state *label*."""
        return set(self.states.get(label, {}).keys())
    
    def analyze(self):
        if not self.analyzed:
            self.compute_path_conditions()
            self.populate_value_summaries()
            self.analyzed = True
    
    def compute_path_conditions(self) -> None:
        """Iteratively compute path conditions for each state until fixpoint."""
        self.path_conditions = {
            label: z3.BoolVal(False) for label in self.states
        }
        self.path_conditions[self.initial_label] = z3.BoolVal(True)
        changed = True
        while changed:
            changed = False
            for label in self.states:
                for t in self.transitions_to(label):
                    src_pc = self.path_conditions[t.src]
                    new_pc = z3.simplify(z3.Or(self.path_conditions[label], z3.And(src_pc, t.guard)))
                    if not new_pc.eq(self.path_conditions[label]):
                        self.path_conditions[label] = new_pc
                        changed = True
    
    # ----------------------------------------------------------------
    # Symbolic execution
    # ----------------------------------------------------------------

    def populate_value_summaries(self) -> None:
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

        init_summaries: dict[str, State] = {}
        for label, orig in self._init_exprs.items():
            pred_state: State = {}
            self.state_sym_vars[label] = orig
            for var, expr in orig.items():
                if var in self.input_constraints:
                    pred_state[var] = self.input_constraints[var]
                else:
                    v = var.to_z3(expr.sort())
                    pred_state[var] = v == expr
            self.states[label] = pred_state
            init_summaries[label] = dict(pred_state)

        # Step 2: Fixpoint iteration
        changed = True
        while changed:
            changed = False
            for label in self.states:
                incoming = self.transitions_to(label)
                if not incoming:
                    continue

                base = init_summaries.get(label, {})
                new_state = self._compute_state_summary(incoming, base)
                if not self._state_eq(self.states[label], new_state):
                    self.states[label] = new_state
                    changed = True

                base_sym_vars = self._init_exprs.get(label, {})
                new_sym_vars = self._compute_state_sym_vars(incoming, base_sym_vars)
                old_sym_vars = self.state_sym_vars.get(label, {})
                if not self._state_eq(old_sym_vars, new_sym_vars):
                    self.state_sym_vars[label] = new_sym_vars
                    changed = True

    def _compute_state_summary(
        self, incoming: list[Transition], base: State,
    ) -> State:
        """Compute the value summary for a state from its incoming edges.

        base contains the boundary condition for initial states (equality
        predicates from the initial context). These are always included.
        """
        var_formulas: dict[Var, list[z3.ExprRef]] = {}

        # Include boundary conditions from initial state
        for var, pred in base.items():
            var_formulas.setdefault(var, []).append(pred)

        for t in incoming:
            contract = self.contracts.get(t.action)
            src_state = self.states.get(t.src, {})

            # Variables updated by δ_τ
            for var in t.update:
                if contract is not None:
                    # Substitute contract params with the z3 variable
                    # for each Var argument (using the param's sort)
                    subs = []
                    for i, arg in enumerate(t.args):
                        if i < len(contract.params) and isinstance(arg, Var):
                            subs.append(
                                (contract.params[i],
                                 arg.to_z3(contract.params[i].sort()))
                            )
                    post = contract.post
                    if subs:
                        post = z3.substitute(post, *subs)
                    # Substitute contract result with the variable's own
                    # z3 constant so the summary is a self-contained
                    # predicate over state variable names.
                    post = z3.substitute(
                        post,
                        (contract.result,
                         var.to_z3(contract.result.sort())),
                    )
                    var_formulas.setdefault(var, []).append(post)
                else:
                    var_formulas.setdefault(var, []).append(
                        z3.BoolVal(True)
                    )

            # Carried-forward variables (in source but not updated)
            for var, summary in src_state.items():
                if var not in t.update:
                    var_formulas.setdefault(var, []).append(summary)

        # Combine: single formula kept as-is, multiple → disjunction
        new_state: State = {}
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

    def _compute_state_sym_vars(
        self,
        incoming: list[Transition],
        base_sym_vars: dict[Var, z3.ExprRef],
    ) -> dict[Var, z3.ExprRef]:
        """Compute symbolic variable representatives for a state from its incoming edges.

        For variables updated by a transition, creates a z3 Const with the sort
        derived from the contract's result (or the update expression if no contract).
        For variables carried forward unchanged, inherits the source state's
        symbolic representative. base_sym_vars provides the boundary conditions
        for initial states (the original concrete expressions).
        """
        result: dict[Var, z3.ExprRef] = dict(base_sym_vars)

        for t in incoming:
            src_sym_vars = self.state_sym_vars.get(t.src, {})

            # Variables updated by this transition
            for var, update_expr in t.update.items():
                if var in result and result[var].sort() != update_expr.sort():
                    raise TypeError(
                        f"Type mismatch for variable {var.name!r} at state: "
                        f"existing sort {result[var].sort()} vs update sort {update_expr.sort()}"
                    )
                result[var] = var.to_z3(update_expr.sort())

            # Variables carried forward from source
            for var, sym_expr in src_sym_vars.items():
                if var not in t.update and var not in result:
                    result[var] = sym_expr

        return result

    @staticmethod
    def _state_eq(s1: State, s2: State) -> bool:
        """Check if two state summaries are structurally identical."""
        if s1.keys() != s2.keys():
            return False
        return all(s1[v].eq(s2[v]) for v in s1)

    @staticmethod
    def from_json(plan_json: dict, tool_registry) -> Plan:
        from ..utils import compile_plan
        from anchor.api.planner import _plan_json_to_def
        return compile_plan(_plan_json_to_def(plan_json), tool_registry.tool_defs,
                            tool_registry.nominal_ctx, tool_registry.nominal_pyty_ctx)

