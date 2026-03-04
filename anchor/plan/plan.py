"""
Plan representation: G = (S, S₀, A, Γ, T, F)

A plan is the static structure that guides and constrains an agentic system.
States are identified by string labels; each label maps to a symbolic
variable summary (State = dict[Var, z3.ExprRef]).
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    initial_states: set[str]
    actions: set[str]
    contracts: dict[str, ActionContract]
    transitions: list[Transition]
    accepting: set[str]

    # -- internal index, built in __post_init__ --
    _transitions_by_src: dict[str, list[Transition]] = field(
        default_factory=dict, init=False, repr=False,
    )
    _transition_by_dst: dict[str, list[Transition]] = field(
        default_factory=dict, init=False, repr=False,
    )

    def __post_init__(self) -> None:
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
        # Step 1: Convert initial state summaries to equality predicates.
        # {Var("x"): x_z3} → {Var("x"): (x == x_z3)}
        # This makes all summaries uniformly BoolRef.
        init_summaries: dict[str, State] = {}
        for label in self.initial_states:
            state = self.states[label]
            pred_state: State = {}
            for var, expr in state.items():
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
                new_state[var] = z3.Or(*unique)
        return new_state

    @staticmethod
    def _state_eq(s1: State, s2: State) -> bool:
        """Check if two state summaries are structurally identical."""
        if s1.keys() != s2.keys():
            return False
        return all(s1[v].eq(s2[v]) for v in s1)

