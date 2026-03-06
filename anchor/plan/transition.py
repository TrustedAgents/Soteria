"""
Transition data structure and argument resolution.

A transition τ = (src, φ, dst, f, v̄, δ) corresponds to
Section 1.2 of the formalization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import z3

# ---------------------------------------------------------------------------
# Core types
# ---------------------------------------------------------------------------

# A value: any Python object (constant c, or structured f(v1,...,vn)).
Val = Any

# Context: partial map from variable name (str) to Val.
# Absence of a key means the variable is not in the domain.
Context = dict[str, Val]


def ctx_update(sigma: Context, delta: Context) -> Context:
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

    def to_z3_array(self, elem_sort: z3.SortRef = None) -> z3.ArrayRef:
        """Create a z3 Array constant for Int-indexed arrays."""
        if elem_sort is None:
            elem_sort = z3.IntSort()
        return z3.Array(self.name, z3.IntSort(), elem_sort)

    def to_z3_dict(self, val_sort: z3.SortRef = None) -> z3.ArrayRef:
        """Create a z3 Array constant for String-keyed dicts."""
        if val_sort is None:
            val_sort = z3.IntSort()
        return z3.Array(self.name, z3.StringSort(), val_sort)

    def __repr__(self) -> str:
        return f"Var({self.name!r})"


# ---------------------------------------------------------------------------
# Symbolic state
# ---------------------------------------------------------------------------

# A symbolic state: mapping from Var to z3 expressions.
# Represents the variable summary at a plan node.
State = dict[Var, z3.ExprRef]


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
    sigma: Context,
) -> tuple[Val, ...] | None:
    """
    Resolve a transition's argument tuple against context sigma.

    Each element is resolved as:
      Var(name) → sigma[name]; returns None if name ∉ dom(sigma)
      anything else → used as a literal Val

    Returns the resolved tuple, or None if any variable is unbound.
    """
    resolved: list[Val] = []
    for a in args:
        if isinstance(a, Var):
            if a.name not in sigma:
                return None
            resolved.append(sigma[a.name])
        else:
            resolved.append(a)
    return tuple(resolved)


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
    args: tuple[Var | Val, ...]
    guard: z3.BoolRef = field(default_factory=lambda: z3.BoolVal(True))
    update: dict[Var, z3.ExprRef] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Array / dictionary sort factories and operations
# ---------------------------------------------------------------------------

def array_sort(elem: z3.SortRef = None) -> z3.SortRef:
    """z3 ArraySort for Int-indexed arrays with given element sort."""
    if elem is None:
        elem = z3.IntSort()
    return z3.ArraySort(z3.IntSort(), elem)


def dict_sort(val: z3.SortRef = None) -> z3.SortRef:
    """z3 ArraySort for String-keyed dicts with given value sort."""
    if val is None:
        val = z3.IntSort()
    return z3.ArraySort(z3.StringSort(), val)


def select(arr: z3.ArrayRef, idx) -> z3.ExprRef:
    """Shorthand for z3.Select — read arr[idx]."""
    return z3.Select(arr, idx)


def store(arr: z3.ArrayRef, idx, val) -> z3.ArrayRef:
    """Shorthand for z3.Store — return new array with arr[idx] = val."""
    return z3.Store(arr, idx, val)
