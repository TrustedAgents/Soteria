"""
Transition data structure and argument resolution.

A transition τ = (src, φ, dst, f, v̄, δ) corresponds to
Section 1.2 of the formalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from loguru import logger

import z3

from soteria.utils.expr_parser import TypeEnv

# ---------------------------------------------------------------------------
# Core types
# ---------------------------------------------------------------------------

# A value: any Python object (constant c, or structured f(v1,...,vn)).
Val = Any

# ConcreteState: partial map from variable name (str) to Val.
# Absence of a key means the variable is not in the domain.
ConcreteState = dict[str, Val]


def ctx_update(sigma: ConcreteState, delta: ConcreteState) -> ConcreteState:
    """Return σ[δ] — new context with delta merged on top of sigma."""
    result = dict(sigma)
    result.update(delta)
    return result


# ---------------------------------------------------------------------------
# Variable reference
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    """
    A variable reference.

    In a transition's argument list, Var("x") means "look up x in the
    current context σ".  Any other Python value is treated as a literal
    constant (Val), including plain strings like "Paris".
    """

    name: str

    def to_z3(self, sort: z3.SortRef = None) -> z3.ExprRef:
        """Create a z3 constant for this variable with the given sort."""
        if sort is None:
            sort = z3.IntSort()
        return z3.Const(self.name, sort)

    def to_z3_list(self, elem_sort: z3.SortRef = None) -> z3.ExprRef:
        """Create a z3 constant for lists (ListArr Datatype)."""
        from soteria.utils.compile import list_sort
        if elem_sort is None:
            elem_sort = z3.IntSort()
        return z3.Const(self.name, list_sort(elem_sort))

    # Keep old name as alias
    to_z3_array = to_z3_list

    def to_z3_dict(self, val_sort: z3.SortRef = None) -> z3.ExprRef:
        """Create a z3 constant for dicts (DictMap Datatype)."""
        from soteria.utils.compile import dict_sort
        if val_sort is None:
            val_sort = z3.IntSort()
        return z3.Const(self.name, dict_sort(z3.StringSort(), val_sort))
    
    @staticmethod
    def z3_var(name: str, sort: z3.SortRef = None) -> z3.ExprRef:
        """Create a z3 constant for the given variable name and sort."""
        if sort is None:
            sort = z3.IntSort()
        return z3.Const(name, sort)

    def __repr__(self) -> str:
        return f"Var({self.name!r})"
    
    def __str__(self) -> str:
        return f"${self.name}"
    
    def __hash__(self) -> int:
        return hash(self.name)

# ---------------------------------------------------------------------------
# Symbolic state
# ---------------------------------------------------------------------------

# A symbolic state: mapping from variable names to z3 expressions.
# Represents the variable summary at a plan node.
AbsState = dict[str, z3.ExprRef]


# ---------------------------------------------------------------------------
# Action contract
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionContract:
    """
    Γ(f) = (Pre, Post).

    params : z3 constants for the action's input parameters (v̄)
    result : z3 constant for the action's return value (r)
    pre    : P(v̄) — precondition as a z3 formula over params
    post   : Q(v̄, r) — postcondition as a z3 formula over params and result
    """

    params: tuple[z3.ExprRef, ...]
    result: z3.ExprRef
    pre: z3.BoolRef
    post: z3.BoolRef


# ---------------------------------------------------------------------------
# Argument resolution
# ---------------------------------------------------------------------------

def resolve_args(
    args: tuple[Var | Val, ...],
    sigma: ConcreteState,
    state: TypeEnv,
    nominal_py_ctx: dict[str, type],
    sort_ctx: dict[str, z3.SortRef]
) -> tuple[Val, ...] | None:
    """
    Resolve a transition's argument tuple against context sigma.

    Each element is resolved as:
      Var(name) → sigma[name]; returns None if name ∉ dom(sigma)
      anything else → used as a literal Val

    Returns the resolved tuple, or None if any variable is unbound.
    """
    from soteria.utils.compile import eval_expr, eval_z3, to_z3
    resolved: list[Val] = []
    for a in args:
        if isinstance(a, Var):
            if a.name not in sigma:
                return None
            resolved.append(sigma[a.name])
        elif isinstance(a, z3.ExprRef):
            # Evaluate compiled Z3 expression directly — avoid the fragile
            # str(z3_expr) → parse_expr round-trip which breaks on Z3's
            # internal representations (e.g., Store/Select rendered as []).
            subs = []
            for name, ty in state.items():
                if name in sigma:
                    subs.append((Var.z3_var(name, ty), to_z3(sigma[name], ty)))
            evaluated = z3.simplify(z3.substitute(a, *subs)) if subs else a
            resolved.append(eval_z3(evaluated, nominal_py_ctx))
        else:
            resolved.append(eval_expr(str(a), sigma, state, nominal_py_ctx, sort_ctx))
    return tuple(resolved)


# ---------------------------------------------------------------------------
# LLM-Eval specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LLMEvalSpec:
    """Compiled specification for an llm_eval construct.

    At verification time, ``ensures`` is assumed as an axiom (postcondition).
    At runtime, the LLM is prompted to produce values satisfying ``ensures``,
    and the postcondition is checked concretely.

    Attributes
    ----------
    output_names : tuple[str, ...]
        Names of the output variables (in declaration order).
    output_sorts : tuple[z3.SortRef, ...]
        Z3 sorts for each output variable.
    output_type_strs : tuple[str, ...]
        DSL type strings for each output (used in prompt construction).
    arg_names : tuple[str, ...]
        Names of context arguments passed to the LLM.
    ensures : z3.BoolRef
        Postcondition φ over output variables and args.
    ensures_str : str
        Original DSL string of the ensures clause (used in prompt construction).
    hint : str | None
        Optional natural-language instruction for the LLM.
    retries : int
        Max retries on ensures failure (default 3).
    model : str | None
        Optional model identifier (None = use system default).
    arg_sorts : tuple[z3.SortRef, ...]
        Z3 sorts for each context argument (parallel to arg_names).
    """
    output_names: tuple[str, ...]
    output_sorts: tuple[z3.SortRef, ...]
    output_type_strs: tuple[str, ...]
    arg_names: tuple[str, ...]
    arg_sorts: tuple[z3.SortRef, ...]
    ensures: z3.BoolRef
    ensures_str: str
    hint: str | None = None
    retries: int = 3
    model: str | None = None


# ---------------------------------------------------------------------------
# Foreach specification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ForeachSpec:
    """Compiled specification for a foreach construct.

    At verification time, preconditions are checked universally
    (ForAll elements passing the guard, Pre holds). Postconditions
    are per-element: each result satisfies Post_tool.

    At runtime, the tool is called for each element; results are
    collected into a list assigned to ``result_var``.
    """
    elem_var: str                       # bound element variable name
    list_expr: z3.ExprRef               # compiled list expression
    elem_guard: z3.BoolRef | None       # optional per-element filter
    action: str                         # tool name called per element
    tool_contract: ActionContract       # the tool's contract
    args_template: tuple                # args with elem_var as free variable
    result_sort: z3.SortRef             # ListArr(tool_return_sort)
    result_var: str                     # variable name for $__foreach_results__


# ---------------------------------------------------------------------------
# Transition
# ---------------------------------------------------------------------------

@dataclass
class Transition:
    """
    τ = (src, φ, dst, f, v̄, δ)

    src    : q ∈ S   — source state label
    dst    : q' ∈ S  — target state label
    action : f ∈ A   — action to execute
    args   : v̄ = (v_1, ..., v_k) — each element is either a Var (looked up
             in the current context) or a literal Val constant.
    guard  : φ — z3 BoolRef; the transition is enabled when φ holds
    update : δ — maps Var to z3 expression, describing how each variable
             changes. Variables absent from δ are carried forward unchanged.
    """

    src: str
    dst: str
    action: str
    args: tuple[Var | z3.ExprRef]
    raw_args: tuple[Var | Val]
    return_type: z3.SortRef
    contract: ActionContract
    guard: z3.BoolRef = field(default_factory=lambda: z3.BoolVal(True))
    update: dict[str, z3.ExprRef] = field(default_factory=dict)
    # Sub-plan invocation fields
    is_sub_plan: bool = False
    sub_plan_name: str | None = None
    invoke_outcome: str | None = None  # "accepted" or "halted"
    sub_plan_output_bindings: list[str] | None = None
    # LLM-eval specification (non-None iff action == "$llm_eval")
    llm_eval_spec: LLMEvalSpec | None = None
    # Foreach specification (non-None iff action == "$foreach")
    foreach_spec: 'ForeachSpec | None' = None

    def result_var_name(self) -> str:
        from soteria import RESULT_VAR_NAME
        return f"{RESULT_VAR_NAME}_{self.action}_{id(self)}"
    
    def result_var(self) -> z3.ExprRef:
        return z3.Const(self.result_var_name(), self.return_type)
