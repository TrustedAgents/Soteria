"""Specification language for plan verification.

Specs are trees of quantified constraints over call nodes and variable
nodes.  Quantified identifiers (``QCall``, ``QVar``) are declared once
and reused in both quantifier heads and predicate bodies, following
z3-style quantification.

Example
-------
>>> c1 = QCall("c1", action="cancel_reservation")
>>> c2 = QCall("c2", action="get_reservation_details")
>>> v = Verifier(plan)
>>> v.add(
...     ForAll(c1, body=
...         Exists(c2, body=
...             And(
...                 HappensBefore(c2, c1),
...                 ValueFlows(OutputOf(c2, "reservation_id"),
...                           InputOf(c1, 0)),
...             )
...         )
...     )
... )
>>> ok, results = v.check_all()

Variable quantification
-----------------------
>>> v = QVar("v")
>>> ForAllVar(v,
...     where=ValueFlows(v, InputOf(c1, 0)),
...     body=Constraint(lambda x: x > 0, v))
"""
import z3
import functools
from loguru import logger
from abc import ABC, abstractmethod

from typing import Callable

from .pgraph import (
    ProvGraph, CallNode, VarNode, StateNode,
    value_flows as _value_flows, happened as _happened,
    _free_vars,
)
from anchor.plan.transition import Var

# Environment: maps bound names to CallNode or VarNode instances
Env = dict[str, CallNode | VarNode | StateNode]


# ---------------------------------------------------------------------------
# Quantified identifiers
# ---------------------------------------------------------------------------

class Quantifier(ABC): ...

class QCall(Quantifier):
    """Quantified call-node identifier.

    Declared once and used in ``ForAll``/``Exists`` (as the quantifier
    target) and in ``InputOf``/``OutputOf``/``HappensBefore`` (as a
    reference to the bound call node).

    Parameters
    ----------
    name : str
        Binding name in the environment.
    action : str
        Action name to match against transitions.
    """

    def __init__(self, name: str, *, action: str):
        self.name = name
        self.action = action

    def __repr__(self) -> str:
        return f"QCall({self.name!r}, action={self.action!r})"
    

class QState(Quantifier):
    """Quantified state identifier.

    Declared once and used in ``ForAll``/``Exists`` (as the quantifier
    target) and in ``HappenedAtState`` (as a reference to the bound state).

    Parameters
    ----------
    name : str
        Binding name in the environment.
    """

    def __init__(self, name: str):
        self.name = name

    def __repr__(self) -> str:
        return f"QState({self.name!r})"


# ---------------------------------------------------------------------------
# Variable references  (resolve to z3 Variable datatype nodes)
# ---------------------------------------------------------------------------

class VarRef(ABC):
    """A reference to plan variable(s), resolved against the current env.

    Three resolution modes support different analysis engines:

    - ``resolve_all``: returns z3 Variable datatype nodes for each
      constituent free variable (for fixedpoint flow analysis).
    - ``resolve_var_nodes``: returns VarNode objects for each constituent
      free variable (for collecting SMT assumptions).
    - ``resolve_expr``: returns the z3 symbolic expression itself
      (for constraint predicates).
    """

    @abstractmethod
    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:
        """Resolve to z3 Variable datatype nodes (for flow analysis).

        Returns one node per constituent free variable.
        """
        ...

    @abstractmethod
    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:
        """Resolve to VarNode objects (for SMT constraint analysis).

        Returns one node per constituent free variable.
        """
        ...

    @abstractmethod
    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:
        """Resolve to the z3 symbolic expression (for constraint analysis).

        For simple Var references: the state-qualified z3 symbolic constant.
        For expressions: the expression with state-qualified free variables.
        extra_ctx tracks variables created for action results after each transition.
        """
        ...

    @abstractmethod
    def describe(self) -> str:
        ...


class QVar(VarRef, Quantifier):
    """Quantified variable-node identifier.

    Declared once and used in ``ForAllVar``/``ExistsVar`` (as the
    quantifier target) and directly as a ``VarRef`` in predicates
    like ``DataFlows`` and ``Constraint``.
    """

    def __init__(self, name: str):
        self.name = name

    def _get_vn(self, env: Env) -> VarNode:
        vn = env[self.name]
        if not isinstance(vn, VarNode):
            raise TypeError(
                f"QVar({self.name!r}) expected a VarNode binding, "
                f"got {type(vn).__name__}"
            )
        return vn

    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:  # noqa: ARG002
        return [self._get_vn(env).z3_node]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:  # noqa: ARG002
        return [self._get_vn(env)]

    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:  # noqa: ARG002
        return self._get_vn(env).z3_var

    def describe(self) -> str:
        return f"${self.name}"

    def __repr__(self) -> str:
        return f"QVar({self.name!r})"


class InputOf(VarRef):
    """The *index*-th input argument of the bound call node *qcall*.

    Handles both ``Var`` references and arbitrary z3 expressions:

    - For flow analysis (``resolve_all``): returns vnodes for all free
      variables in the argument.
    - For constraint analysis (``resolve_expr``): returns the full
      expression with free variables qualified to the source state.
    """

    def __init__(self, qcall: QCall, index: int | str):
        self.qcall = qcall
        self.index = index
        self._arg_index = None

    def _get_arg_and_state(self, env: Env) -> tuple:
        """Return (arg, src_state_label) for the input argument."""
        call = env[self.qcall.name]
        idx = self._arg_index or self._get_arg_index(call, self.index)
        return call.transition.args[idx], call.src.label

    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:
        arg, state = self._get_arg_and_state(env)
        if isinstance(arg, Var):
            return [pgraph.vnode_of(arg.name, state)]
        return [pgraph.vnode_of(name, state) for name in _free_vars(arg)]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:
        arg, state = self._get_arg_and_state(env)
        if isinstance(arg, Var):
            return [pgraph.get_var_node(arg.name, state)]
        return [pgraph.get_var_node(name, state) for name in _free_vars(arg)]

    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:
        call = env[self.qcall.name]
        idx = self._arg_index or self._get_arg_index(call, self.index)
        arg = call.transition.args[idx]
        state = call.src.label
        if isinstance(arg, Var):
            return pgraph.get_var_node(arg.name, state).z3_var
        # Substitute free vars with state-qualified z3 vars
        expr = arg
        for name in _free_vars(arg):
            vn = pgraph.get_var_node(name, state)
            orig_var = z3.Const(name, vn._z3_type)
            expr = z3.substitute(expr, (orig_var, vn.z3_var))
        for v in _free_vars(expr):
            if not pgraph.has_var(v, state):
                raise ValueError(f"Free variable {v!r} not found in provenance graph at state {state!r}")
        return expr

    def _get_arg_index(self, call: CallNode, index: int | str) -> int:
        if isinstance(index, int):
            self._arg_index = index
            return index

        for i, param in enumerate(call.transition.contract.params):
            if param.decl().name() == index:
                self._arg_index = i
                return i
        logger.error(f"[Verify] InputOf index {index!r} not found in contract parameters for action {call.transition.action!r}")
        exit(1)

    def describe(self) -> str:
        return f"input({self.qcall.name}, {self.index})"


class OutputOf(VarRef):
    """A variable produced (defined) by the bound call node *qcall*.

    Resolves to the variable *var_name* at the destination state of the call.
    """

    def __init__(self, qcall: QCall):
        self.qcall = qcall

    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:
        call = env[self.qcall.name]
        return [pgraph.vnode_of(call.transition.result_var_name(), call.dst.label)]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:
        call = env[self.qcall.name]
        return [pgraph.get_var_node(call.transition.result_var_name(), call.dst.label)]

    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:
        # when reasoning with SMT, this should be exactly the $__result__
        # we create a new variable representing the output and add a side condition
        # using the call's postcondition
        call: CallNode = env[self.qcall.name]
        return pgraph.plan.states[call.dst.label][call.transition.result_var_name()]

    def describe(self) -> str:
        return f"output({self.qcall.name})"


class VarAt(VarRef):
    """An arbitrary variable at a fixed state (not bound to a quantifier)."""

    def __init__(self, var_name: str, state_label: str):
        self.var_name = var_name
        self.state_label = state_label

    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:  # noqa: ARG002
        return [pgraph.vnode_of(self.var_name, self.state_label)]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:  # noqa: ARG002
        return [pgraph.get_var_node(self.var_name, self.state_label)]

    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:  # noqa: ARG002
        return pgraph.get_var_node(self.var_name, self.state_label).z3_var

    def describe(self) -> str:
        return f"{self.var_name}@{self.state_label}"


# ---------------------------------------------------------------------------
# Spec AST
# ---------------------------------------------------------------------------

class Spec(ABC):
    """Base class for specification predicates."""

    @abstractmethod
    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        """Evaluate this spec under *env*.  Returns True iff the spec holds."""
        ...

    @abstractmethod
    def describe(self) -> str:
        """Human-readable representation."""
        ...


# -- Quantifiers ------------------------------------------------------------

class ForallCall(Spec):
    def __init__(self, qcall: QCall, *, body: 'Spec'):
        self.qcall = qcall
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        calls = [
            c for c in pgraph.ctx._call_by_id.values()
            if c.transition.action == self.qcall.action
        ]
        if len(calls) == 0:
            logger.warning(f"[Spec] ForAll {self.qcall.name}:{self.qcall.action!r} has no matching calls in the plan")
            return True
        for c in calls:
            if not _is_reachable(c, pgraph):
                continue
            new_env = {**env, self.qcall.name: c}
            if not self.body.check(pgraph, new_env, proof_cache):
                logger.warning(
                    f"[Spec] ForAll {self.qcall.name}:{self.qcall.action!r} "
                    f"failed at {c.src.label}--{c.transition.action}-->{c.dst.label}"
                )
                return False
        return True

    def describe(self) -> str:
        return f"∀ {self.qcall.name}:{self.qcall.action!r}. {self.body.describe()}"


class ExistsCall(Spec):
    def __init__(self, qcall: QCall, *, body: 'Spec'):
        self.qcall = qcall
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        calls = pgraph.ctx._call_by_action.get(self.qcall.action, [])
        if len(calls) == 0:
            logger.warning(f"[Spec] Exists {self.qcall.name}:{self.qcall.action!r} has no matching calls in the plan")
            return False
        for c in calls:
            new_env = {**env, self.qcall.name: c}
            if self.body.check(pgraph, new_env, proof_cache):
                return True
        return False

    def describe(self) -> str:
        return f"∃ {self.qcall.name}:{self.qcall.action!r}. {self.body.describe()}"


class ForAllVar(Spec):
    """Universal quantification over variable nodes.

    Semantics: ``ForAllVar(v, where=P, body=Q)`` means
    ``forall v. P(v) => Q(v)``.  Variables at unreachable states
    are skipped.

    Parameters
    ----------
    qvar : QVar
        Quantified variable identifier.
    body : Spec
        The property that must hold for every matching variable.
    where : Spec | None
        Optional filter predicate evaluated with *qvar* bound.
        Only variables satisfying the filter are checked against *body*.
    """

    def __init__(self, qvar: QVar, *, body: 'Spec', where: 'Spec | None' = None):
        self.qvar = qvar
        self.body = body
        self.where = where

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        for vn in pgraph.ctx._var_by_id.values():
            if not _is_state_reachable(vn.at_state, pgraph):
                continue
            new_env = {**env, self.qvar.name: vn}
            if self.where is not None and not self.where.check(pgraph, new_env, proof_cache):
                continue
            if not self.body.check(pgraph, new_env, proof_cache):
                logger.warning(
                    f"[Spec] ForAllVar {self.qvar.name} failed at {vn.name}"
                )
                return False
        return True

    def describe(self) -> str:
        w = f" | {self.where.describe()}" if self.where else ""
        return f"∀var {self.qvar.name}{w}. {self.body.describe()}"


class ExistsVar(Spec):
    """Existential quantification over variable nodes.

    Semantics: ``ExistsVar(v, where=P, body=Q)`` means
    ``exists v. P(v) /\\ Q(v)``.

    Parameters
    ----------
    qvar : QVar
        Quantified variable identifier.
    body : Spec
        The property that must hold for some matching variable.
    where : Spec | None
        Optional filter predicate.
    """

    def __init__(self, qvar: QVar, *, body: 'Spec', where: 'Spec | None' = None):
        self.qvar = qvar
        self.body = body
        self.where = where

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        for vn in pgraph.ctx._var_by_id.values():
            new_env = {**env, self.qvar.name: vn}
            if self.where is not None and not self.where.check(pgraph, new_env, proof_cache):
                continue
            if self.body.check(pgraph, new_env, proof_cache):
                return True
        return False

    def describe(self) -> str:
        w = f" | {self.where.describe()}" if self.where else ""
        return f"∃var {self.qvar.name}{w}. {self.body.describe()}"
    
class ForAllState(Spec):
    def __init__(self, qstate: QState, *, body: 'Spec'):
        self.qstate = qstate
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        for s in pgraph.ctx._state_by_id.values():
            new_env = {**env, self.qstate.name: s}
            if not self.body.check(pgraph, new_env, proof_cache):
                logger.warning(
                    f"[Spec] ForAllState {self.qstate.name} failed at {s.label}"
                )
                return False
        return True

    def describe(self) -> str:
        return f"∀state {self.qstate.name}. {self.body.describe()}"
    
class ExistsState(Spec):
    def __init__(self, qstate: QState, *, body: 'Spec'):
        self.qstate = qstate
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        for s in pgraph.ctx._state_by_id.values():
            new_env = {**env, self.qstate.name: s}
            if self.body.check(pgraph, new_env, proof_cache):
                return True
        return False

    def describe(self) -> str:
        return f"∃state {self.qstate.name}. {self.body.describe()}"


# -- Logical connectives ----------------------------------------------------

class And(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        return all(c.check(pgraph, env, proof_cache) for c in self.children)

    def describe(self) -> str:
        return "(" + " ∧ ".join(c.describe() for c in self.children) + ")"


class Or(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        return any(c.check(pgraph, env, proof_cache) for c in self.children)

    def describe(self) -> str:
        return "(" + " ¬ ".join(c.describe() for c in self.children) + ")"


class Not(Spec):
    def __init__(self, child: Spec):
        self.child = child

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        return not self.child.check(pgraph, env, proof_cache)

    def describe(self) -> str:
        return f"\u00ac{self.child.describe()}"


class Implies(Spec):
    def __init__(self, premise: Spec, conclusion: Spec):
        self.premise = premise
        self.conclusion = conclusion

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        if not self.premise.check(pgraph, env, proof_cache):
            return True  # vacuously true
        return self.conclusion.check(pgraph, env, proof_cache)

    def describe(self) -> str:
        return f"({self.premise.describe()} ⇒ {self.conclusion.describe()})"


# -- Predicates -------------------------------------------------------------

class HappensBefore(Spec):
    """Action of *before* must have executed before *after* fires.

    Checks ``Happened(after.src._id, before.action, d=0)`` via the
    fixedpoint solver -- i.e., the before-action reached the after-call's
    source state through an acyclic (forward-edge-only) derivation.
    """

    def __init__(self, before: QCall, after: QCall, cyclic: bool = False):
        self.before = before
        self.after = after
        self.cyclic = cyclic

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        before_call = env[self.before.name]
        after_call = env[self.after.name]
        if (after_call.src._id, before_call._id) in proof_cache[HappensBefore]:
            return proof_cache[HappensBefore][(after_call.src._id, before_call._id)]
        proof_cache[HappensBefore][(after_call.src._id, before_call._id)] = _happened(after_call.src._id, before_call._id, pgraph, depth=0 if not self.cyclic else 1)
        return proof_cache[HappensBefore][(after_call.src._id, before_call._id)]

    def describe(self) -> str:
        return f"({self.before.name} ≺ {self.after.name})"
    
class SameCall(Spec):
    """The two QCalls refer to the same call node instance."""
    def __init__(self, call1: QCall, call2: QCall):
        self.call1 = call1
        self.call2 = call2

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        c1 = env[self.call1.name]
        c2 = env[self.call2.name]
        return c1._id == c2._id

    def describe(self) -> str:
        return f"SameCall({self.call1.name}, {self.call2.name})"


class ValueFlows(Spec):
    """Data flows from *from_ref* to *to_ref* through the provenance graph.

    When either reference resolves to multiple variables (e.g. an
    expression input with several free variables), data is considered
    to flow if it flows from **any** source variable to **any**
    destination variable.
    """

    def __init__(self, from_ref: VarRef, to_ref: VarRef):
        self.from_ref = from_ref
        self.to_ref = to_ref

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        srcs = self.from_ref.resolve_all(pgraph, env)
        dsts = self.to_ref.resolve_all(pgraph, env)
        cache = proof_cache[ValueFlows]
        for src in srcs:
            for dst in dsts:
                if (src.get_id(), dst.get_id()) in cache:
                    return cache[(src.get_id(), dst.get_id())]
                cache[(src.get_id(), dst.get_id())] = _value_flows(src, dst, pgraph)
                if cache[(src.get_id(), dst.get_id())]:
                    return True
        return False

    def describe(self) -> str:
        return f"Flows({self.from_ref.describe()} ~> {self.to_ref.describe()})"

class IsInputOf(Spec):
    """The variable reference is an input to the given call."""
    def __init__(self, var_ref: VarRef, call: QCall):
        self.var_ref = var_ref
        self.call = call

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        call = env[self.call.name]
        cache = proof_cache[IsInputOf]

        var_nodes = self.var_ref.resolve_var_nodes(pgraph, env)
        call_id = call._id

        for vn in var_nodes:
            if (vn._id, call_id) in cache and cache[(vn._id, call_id)]:
                return True
            cache[(vn._id, call_id)] = any(pgraph._uses(vn._id, call_id) for vn in var_nodes)
            if cache[(vn._id, call_id)]:
                return True
        return False


    def describe(self) -> str:
        return f"IsInputOf({self.var_ref.describe()}, {self.call.name})"
    
class IsOutputOf(Spec):
    """The variable reference is an output of the given call."""
    def __init__(self, var_ref: VarRef, call: QCall):
        self.var_ref = var_ref
        self.call = call

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        call = env[self.call.name]
        cache = proof_cache[IsOutputOf]

        var_nodes = self.var_ref.resolve_var_nodes(pgraph, env)
        call_id = call._id

        for vn in var_nodes:
            if (vn._id, call_id) in cache and cache[(vn._id, call_id)]:
                return True
            cache[(vn._id, call_id)] = any(pgraph._defines(vn._id, call_id) for vn in var_nodes)
            if cache[(vn._id, call_id)]:
                return True
        return False

    def describe(self) -> str:
        return f"IsOutputOf({self.var_ref.describe()}, {self.call.name})"


class Constraint(Spec):
    """A boolean predicate over symbolic plan variables, checked via SMT.

    *predicate* is a callable that receives z3 expressions (one per
    *var_refs*) and returns a ``z3.BoolRef``.  Each ``VarRef`` is
    resolved via ``resolve_expr`` -- for plain variables this yields the
    state-qualified z3 constant, for expressions it yields the full z3
    expression with state-qualified free variables.  Value summaries and
    path conditions are collected from all constituent ``VarNode``s.

    Parameters
    ----------
    predicate : Callable[..., z3.BoolRef]
        Function from z3 expressions to a z3 boolean formula.
    *var_refs : VarRef
        Variable references whose z3 expressions are passed to
        *predicate* in order.
    mode : ``'valid'`` | ``'sat'``
        ``'valid'`` (default) -- the predicate must hold for **all**
        valuations consistent with the value summaries (validity check:
        constraints /\\ ~P is UNSAT).
        ``'sat'`` -- the predicate must hold for **some** valuation
        (satisfiability check: constraints /\\ P is SAT).
    name : str | None
        Optional human-readable label for ``describe()``.

    Example
    -------
    >>> c1 = QCall("c1", action="lookup_price")
    >>> c2 = QCall("c2", action="lookup_price")
    >>> Constraint(lambda x, y: x > y,
    ...            OutputOf(c1, "price"), OutputOf(c2, "price"),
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

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        # 1. Resolve each VarRef -> z3 expression
        z3_exprs = [ref.resolve_expr(pgraph, env) for ref in self.var_refs]
        pred = self.predicate(*z3_exprs)
        # 2. Collect value-summary constraints and path conditions
        #    from all constituent VarNodes (deduplicate path conditions
        #    by state id)
        assumptions: list[z3.BoolRef] = []
        seen_states: set[int] = set()
        for ref in self.var_refs:
            for vn in ref.resolve_var_nodes(pgraph, env):
                assumptions.append(vn.constraint)
                sid = vn.at_state._id
                if sid not in seen_states:
                    seen_states.add(sid)
                    assumptions.append(vn.at_state.path_condition)
        # 3. SMT check
        with pgraph.begin_scope(f"[Spec] Constraint: {self.describe()}"):
            for a in assumptions:
                pgraph._solver.add(a)
            if self.mode == "valid":
                # validity: assumptions /\ ~P is UNSAT
                pgraph._solver.add(z3.Not(pred))
                return pgraph._solver.check() == z3.unsat
            else:
                # satisfiability: assumptions /\ P is SAT
                pgraph._solver.add(pred)
                return pgraph._solver.check() == z3.sat

    def describe(self) -> str:
        if self._name:
            return self._name
        refs = ", ".join(r.describe() for r in self.var_refs)
        return f"constraint({refs})"

class HappenedAtState(Spec):
    def __init__(self, call: QCall, state: QState):
        self.call = call
        self.state = state
    
    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        call_node = env[self.call.name]
        state_node = env[self.state.name]
        if (state_node._id, call_node._id) in proof_cache[HappenedAtState]:
            return proof_cache[HappenedAtState][(state_node._id, call_node._id)]
        proof_cache[HappenedAtState][(state_node._id, call_node._id)] = _happened(state_node._id, call_node._id, pgraph, depth=0)
        return proof_cache[HappenedAtState][(state_node._id, call_node._id)]
    
    def describe(self) -> str:
        return f"HappenedAtState({self.call.name}, {self.state.name})"

class IsAccepting(Spec):
    def __init__(self, state: QState):
        self.state = state
    
    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        state_node = env[self.state.name]
        return state_node.label in pgraph.plan.accepting
    
    def describe(self) -> str:
        return f"IsAccepting({self.state.name})"
    
class IsTerminating(Spec):
    def __init__(self, state: QState):
        self.state = state
    
    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> bool:
        state_node = env[self.state.name]
        return state_node.label in pgraph.plan.terminating
    
    def describe(self) -> str:
        return f"IsTerminating({self.state.name})"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cache_reachability(func) -> Callable[[StateNode, ProvGraph], bool]:
    cache = {}
    def wrapper(s: StateNode, pgraph: ProvGraph) -> bool:
        if id(pgraph) not in cache:
            cache.clear()  # clear cache when switching to a new graph
            cache[id(pgraph)] = True  # mark current graph
        key = s.label
        if key not in cache:
            cache[key] = func(s, pgraph)
        return cache[key]
    return wrapper

def _is_reachable(call: CallNode, pgraph: ProvGraph) -> bool:
    """Check whether a call node's source state has a satisfiable path condition."""
    return _is_state_reachable(call.src, pgraph)

@_cache_reachability
def _is_state_reachable(state: StateNode, pgraph: ProvGraph) -> bool:
    """Check whether a state has a satisfiable path condition."""
    with pgraph.begin_scope(f"[Spec] Reachability of {state.label}"):
        pgraph._solver.add(state.path_condition)
        return pgraph._solver.check() != z3.unsat

_Quantifiers = Quantifier | list[Quantifier]

def _check_argument(*args: int | str, ty: tuple[type, ...] = (Quantifier,)):
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for idx in args:
                if isinstance(idx, int) and idx < len(args) and not isinstance(args[idx], ty):
                    raise TypeError(f"Argument {idx} of {func.__name__} must be one of {ty}, got {type(args[idx]).__name__}")
                if isinstance(idx, str) and idx in kwargs and not isinstance(kwargs[idx], ty):
                    raise TypeError(f"Argument '{idx}' of {func.__name__} must be one of {ty}, got {type(kwargs[idx]).__name__}")
            return func(*args, **kwargs)
        return wrapper
    return decorator


def _build_quantification(q: _Quantifiers, body: Spec, func: Callable) -> Spec:
    if not isinstance(q, (QCall, QVar, QState, list)):
        raise TypeError(f"Quantifier must target QCall or QVar, got {type(q).__name__}")
    if isinstance(q, QCall):
        return func(q, body=body)
    elif isinstance(q, QVar):
        return func(q, body=body)
    elif isinstance(q, QState):
        return func(q, body=body)
    else:
        if len(q) == 0:
            raise ValueError("Quantifier list cannot be empty")
        head, *tail = q
        if len(tail) == 0:
            return func(head, body=body)
        else:
            return func(head, body=_build_quantification(tail, body, func))


def ForAll(q: _Quantifiers, *, body: Spec) -> Spec:
    return _build_quantification(q, body,
                                 func=lambda q, body:
                                    ForallCall(q, body=body)        if isinstance(q, QCall)
                                    else ForAllVar(q, body=body)    if isinstance(q, QVar)
                                    else ForAllState(q, body=body))


def Exists(q: _Quantifiers, *, body: Spec) -> Spec:
    return _build_quantification(q, body,
                                 func=lambda q, body:
                                    ExistsCall(q, body=body)        if isinstance(q, QCall)
                                    else ExistsVar(q, body=body)    if isinstance(q, QVar)
                                    else ExistsState(q, body=body))

@_check_argument(0)
def output_of(qcall: QCall) -> OutputOf:
    return OutputOf(qcall)

@_check_argument(0)
def input_of(qcall: QCall, index: int | str) -> InputOf:
    return InputOf(qcall, index)

def call(name: str, action_name: str) -> QCall:
    return QCall(name, action=action_name)

def var(name: str) -> QVar:
    return QVar(name)

@_check_argument(0, 1)
def same_call(c1: QCall, c2: QCall) -> SameCall:
    return SameCall(c1, c2)

@_check_argument(0, 1)
def happens_before(before: QCall, after: QCall, allow_cycle: bool = False) -> HappensBefore:
    return HappensBefore(before, after, cyclic=allow_cycle)

@_check_argument(0, 1)
def has_happened(call: QCall, state: QState) -> HappenedAtState:
    return HappenedAtState(call, state)

@_check_argument(0)
def is_accepting_state(state: QState) -> IsAccepting:
    return IsAccepting(state)

@_check_argument(0)
def is_terminating_state(state: QState) -> IsTerminating:
    return IsTerminating(state)

@_check_argument(0, 1, ty=(VarRef,))
def value_flows(from_ref: VarRef, to_ref: VarRef) -> ValueFlows:
    return ValueFlows(from_ref, to_ref)

def formula(predicate: Callable[..., z3.BoolRef], *var_refs: VarRef,
            name: str = "<unamed>", mode: str = "valid") -> Constraint:
    return Constraint(predicate, *var_refs, mode=mode, name=name)

@_check_argument(0, 1, ty=(VarRef,))
def neq(x: VarRef, y: VarRef) -> Constraint:
    return formula(lambda a, b: a != b, x, y, name=f"{x.describe()} != {y.describe()}")

@_check_argument(0, 1, ty=(VarRef,))
def eq(x: VarRef, y: VarRef) -> Constraint:
    return formula(lambda a, b: a == b, x, y, name=f"{x.describe()} == {y.describe()}")

@_check_argument(0, 1, ty=(VarRef,))
def gt(x: VarRef, y: VarRef) -> Constraint:
    return formula(lambda a, b: a > b, x, y, name=f"{x.describe()} > {y.describe()}")

@_check_argument(0, 1, ty=(VarRef,))
def lt(x: VarRef, y: VarRef) -> Constraint:
    return formula(lambda a, b: a < b, x, y, name=f"{x.describe()} < {y.describe()}")

@_check_argument(0, 1, ty=(VarRef,))
def ge(x: VarRef, y: VarRef) -> Constraint:
    return formula(lambda a, b: a >= b, x, y, name=f"{x.describe()} >= {y.describe()}")

@_check_argument(0, 1, ty=(VarRef,))
def le(x: VarRef, y: VarRef) -> Constraint:
    return formula(lambda a, b: a <= b, x, y, name=f"{x.describe()} <= {y.describe()}")