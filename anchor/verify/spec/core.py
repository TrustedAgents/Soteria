"""Specification language for plan verification.

Specs are trees of quantified constraints over call nodes (transitions).
Quantifiers bind call-node references by action name; predicates relate
the bound nodes via happens-before ordering and data-flow.

Example
-------
>>> v = Verifier(plan)
>>> v.add(
...     ForAll("c1", action="cancel_reservation",
...         Exists("c2", action="get_reservation_details",
...             And(
...                 HappensBefore("c2", "c1"),
...                 DataFlows(OutputOf("c2", "reservation_id"),
...                           InputOf("c1", 0)),
...             )
...         )
...     )
... )
>>> ok, results = v.check_all()
"""
import z3
import abc
from loguru import logger
from abc import ABC, abstractmethod

from typing import Callable

from .pgraph import (
    ProvGraph, CallNode, VarNode, provenance_graph_of,
    value_flows as _value_flows,
)
from anchor.plan.plan import Plan
from anchor.plan.transition import Var

# Environment: maps bound names to CallNode instances
Env = dict[str, CallNode]


# ---------------------------------------------------------------------------
# Variable references  (resolve to z3 Variable datatype nodes)
# ---------------------------------------------------------------------------

class VarRef(ABC):
    """A reference to a plan variable, resolved against the current env."""

    @abstractmethod
    def resolve(self, pgraph: ProvGraph, env: Env) -> z3.DatatypeRef:
        """Resolve to the z3 Variable datatype node (for flow analysis)."""
        ...

    @abstractmethod
    def resolve_node(self, pgraph: ProvGraph, env: Env) -> VarNode:
        """Resolve to the VarNode object (for SMT constraint analysis)."""
        ...

    @abstractmethod
    def describe(self) -> str:
        ...


class InputOf(VarRef):
    """The *index*-th input argument of the bound call node *call_ref*.

    Only works when the argument is a ``Var`` reference (looked-up in
    the source state context).
    """

    def __init__(self, call_ref: str, index: int):
        self.call_ref = call_ref
        self.index = index

    def _arg_name(self, env: Env) -> tuple[str, str]:
        """Return (var_name, state_label) for the input argument."""
        call = env[self.call_ref]
        arg = call.transition.args[self.index]
        if isinstance(arg, Var):
            return arg.name, call.src.label
        raise ValueError(
            f"Argument {self.index} of {call.transition.action!r} is not a Var; "
            f"cannot resolve to a variable node"
        )

    def resolve(self, pgraph: ProvGraph, env: Env) -> z3.DatatypeRef:
        name, state = self._arg_name(env)
        return pgraph.vnode_of(name, state)

    def resolve_node(self, pgraph: ProvGraph, env: Env) -> VarNode:
        name, state = self._arg_name(env)
        return pgraph.get_var_node(name, state)

    def describe(self) -> str:
        return f"input({self.call_ref}, {self.index})"


class OutputOf(VarRef):
    """A variable produced (defined) by the bound call node *call_ref*.

    Resolves to the variable *var_name* at the destination state of the call.
    """

    def __init__(self, call_ref: str, var_name: str):
        self.call_ref = call_ref
        self.var_name = var_name

    def resolve(self, pgraph: ProvGraph, env: Env) -> z3.DatatypeRef:
        call = env[self.call_ref]
        return pgraph.vnode_of(self.var_name, call.dst.label)

    def resolve_node(self, pgraph: ProvGraph, env: Env) -> VarNode:
        call = env[self.call_ref]
        return pgraph.get_var_node(self.var_name, call.dst.label)

    def describe(self) -> str:
        return f"output({self.call_ref}, {self.var_name!r})"


class VarAt(VarRef):
    """An arbitrary variable at a fixed state (not bound to a quantifier)."""

    def __init__(self, var_name: str, state_label: str):
        self.var_name = var_name
        self.state_label = state_label

    def resolve(self, pgraph: ProvGraph, env: Env) -> z3.DatatypeRef:  # noqa: ARG002
        return pgraph.vnode_of(self.var_name, self.state_label)

    def resolve_node(self, pgraph: ProvGraph, env: Env) -> VarNode:  # noqa: ARG002
        return pgraph.get_var_node(self.var_name, self.state_label)

    def describe(self) -> str:
        return f"{self.var_name}@{self.state_label}"


# ---------------------------------------------------------------------------
# Spec AST
# ---------------------------------------------------------------------------

class Spec(ABC):
    """Base class for specification predicates."""

    @abstractmethod
    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        """Evaluate this spec under *env*.  Returns True iff the spec holds."""
        ...

    @abstractmethod
    def describe(self) -> str:
        """Human-readable representation."""
        ...


# -- Quantifiers ------------------------------------------------------------

class ForAll(Spec):
    """Universal quantification over call nodes performing *action*."""

    def __init__(self, name: str, *, action: str, body: 'Spec'):
        self.name = name
        self.action = action
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        calls = [
            c for c in pgraph.ctx._call_by_id.values()
            if c.transition.action == self.action
        ]
        for c in calls:
            # skip unreachable call sites
            if not _is_reachable(c, pgraph):
                continue
            new_env = {**env, self.name: c}
            if not self.body.check(pgraph, new_env):
                logger.warning(
                    f"[Spec] ForAll {self.name}:{self.action!r} failed at "
                    f"{c.src.label}--{c.transition.action}-->{c.dst.label}"
                )
                return False
        return True

    def describe(self) -> str:
        return f"∀ {self.name}:{self.action!r}. {self.body.describe()}"


class Exists(Spec):
    """Existential quantification over call nodes performing *action*."""

    def __init__(self, name: str, *, action: str, body: 'Spec'):
        self.name = name
        self.action = action
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        calls = [
            c for c in pgraph.ctx._call_by_id.values()
            if c.transition.action == self.action
        ]
        for c in calls:
            new_env = {**env, self.name: c}
            if self.body.check(pgraph, new_env):
                return True
        return False

    def describe(self) -> str:
        return f"∃ {self.name}:{self.action!r}. {self.body.describe()}"


# -- Logical connectives ----------------------------------------------------

class And(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        return all(c.check(pgraph, env) for c in self.children)

    def describe(self) -> str:
        return "(" + " ∧ ".join(c.describe() for c in self.children) + ")"


class Or(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        return any(c.check(pgraph, env) for c in self.children)

    def describe(self) -> str:
        return "(" + " ∨ ".join(c.describe() for c in self.children) + ")"


class Not(Spec):
    def __init__(self, child: Spec):
        self.child = child

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        return not self.child.check(pgraph, env)

    def describe(self) -> str:
        return f"¬{self.child.describe()}"


class Implies(Spec):
    def __init__(self, premise: Spec, conclusion: Spec):
        self.premise = premise
        self.conclusion = conclusion

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        if not self.premise.check(pgraph, env):
            return True  # vacuously true
        return self.conclusion.check(pgraph, env)

    def describe(self) -> str:
        return f"({self.premise.describe()} ⇒ {self.conclusion.describe()})"


# -- Predicates -------------------------------------------------------------

class HappensBefore(Spec):
    """Action of *before_ref* must have executed before *after_ref* fires.

    Checks ``Happened(after.src._id, before.action, d=0)`` via the
    fixedpoint solver — i.e., the before-action reached the after-call's
    source state through an acyclic (forward-edge-only) derivation.
    """

    def __init__(self, before_ref: str, after_ref: str):
        self.before_ref = before_ref
        self.after_ref = after_ref

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        before = env[self.before_ref]
        after = env[self.after_ref]
        sat, _ = pgraph._happened(after.src._id, before.transition.action, depth=0)
        return sat

    def describe(self) -> str:
        return f"happens_before({self.before_ref}, {self.after_ref})"


class DataFlows(Spec):
    """Data flows from *from_ref* to *to_ref* through the provenance graph."""

    def __init__(self, from_ref: VarRef, to_ref: VarRef):
        self.from_ref = from_ref
        self.to_ref = to_ref

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        src = self.from_ref.resolve(pgraph, env)
        dst = self.to_ref.resolve(pgraph, env)
        return _value_flows(src, dst, pgraph)

    def describe(self) -> str:
        return f"data_flows({self.from_ref.describe()} ~> {self.to_ref.describe()})"


class Constraint(Spec):
    """A boolean predicate over symbolic plan variables, checked via SMT.

    *predicate* is a callable that receives z3 expressions (one per
    *var_refs*) and returns a ``z3.BoolRef``.  The check asserts the
    value summaries and path conditions for each referenced variable,
    then verifies the predicate via the SMT solver.

    Parameters
    ----------
    predicate : Callable[..., z3.BoolRef]
        Function from z3 expressions to a z3 boolean formula.
    *var_refs : VarRef
        Variable references whose z3 symbolic constants are passed to
        *predicate* in order.
    mode : ``'valid'`` | ``'sat'``
        ``'valid'`` (default) — the predicate must hold for **all**
        valuations consistent with the value summaries (validity check:
        constraints ∧ ¬P is UNSAT).
        ``'sat'`` — the predicate must hold for **some** valuation
        (satisfiability check: constraints ∧ P is SAT).
    name : str | None
        Optional human-readable label for ``describe()``.

    Example
    -------
    >>> Constraint(lambda x, y: x > y,
    ...            OutputOf("c1", "price"), OutputOf("c2", "price"),
    ...            name="c1.price > c2.price")
    """

    def __init__(
        self,
        predicate: Callable[..., z3.BoolRef],
        *var_refs: VarRef,
        mode: str = "valid",
        name: str | None = None,
    ):
        if mode not in ("valid", "sat"):
            raise ValueError(f"mode must be 'valid' or 'sat', got {mode!r}")
        self.predicate = predicate
        self.var_refs = var_refs
        self.mode = mode
        self._name = name

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        # 1. Resolve each VarRef → VarNode
        nodes = [ref.resolve_node(pgraph, env) for ref in self.var_refs]
        # 2. Build the predicate from the z3 symbolic variables
        z3_vars = [n.z3_var for n in nodes]
        pred = self.predicate(*z3_vars)
        # 3. Collect value-summary constraints and path conditions
        #    (deduplicate by state to avoid asserting the same path
        #    condition twice when two vars share a state)
        assumptions: list[z3.BoolRef] = []
        seen_states: set[int] = set()
        for n in nodes:
            assumptions.append(n.constraint)
            sid = n.at_state._id
            if sid not in seen_states:
                seen_states.add(sid)
                assumptions.append(n.at_state.path_condition)
        # 4. SMT check
        with pgraph.begin_scope(f"[Spec] Constraint: {self.describe()}"):
            for a in assumptions:
                pgraph._solver.add(a)
            if self.mode == "valid":
                # validity: assumptions ∧ ¬P is UNSAT
                pgraph._solver.add(z3.Not(pred))
                return pgraph._solver.check() == z3.unsat
            else:
                # satisfiability: assumptions ∧ P is SAT
                pgraph._solver.add(pred)
                return pgraph._solver.check() == z3.sat

    def describe(self) -> str:
        if self._name:
            return self._name
        refs = ", ".join(r.describe() for r in self.var_refs)
        return f"constraint({refs})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_reachable(call: CallNode, pgraph: ProvGraph) -> bool:
    """Check whether a call node's source state has a satisfiable path condition."""
    with pgraph.begin_scope(f"[Spec] Reachability of {call.src.label}"):
        pgraph._solver.add(call.src.path_condition)
        return pgraph._solver.check() != z3.unsat


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------

class Spec(ABC):
    def __init__(self, name: str): ...
    @abc.abstractmethod
    def compile(self, pgraph: ProvGraph) -> z3.BoolRef: ...


class Verifier:
    def __init__(self, plan: Plan):
        self.specs: list[Spec] = []
        self.plan = plan
        self.pgraph = provenance_graph_of(plan)

    def add(self, spec: Spec) -> 'Verifier':
        """Add a specification predicate to be verified."""
        self.specs.append(spec)
        return self

    def check_all(self) -> tuple[bool, list[tuple[Spec, bool, str]]]:
        """Verify all specs.  Returns (all_passed, [(spec, passed, msg), ...])."""
        results: list[tuple[Spec, bool, str]] = []
        all_ok = True
        for spec in self.specs:
            desc = spec.describe()
            logger.info(f"[Verify] Checking: {desc}")
            ok = spec.check(self.pgraph, {})
            msg = f"{'PASS' if ok else 'FAIL'}: {desc}"
            results.append((spec, ok, msg))
            if ok:
                logger.info(f"[Verify]   {msg}")
            else:
                logger.warning(f"[Verify]   {msg}")
                all_ok = False
        return all_ok, results
