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
...                 DataFlows(OutputOf(c2, "reservation_id"),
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
...     where=DataFlows(v, InputOf(c1, 0)),
...     body=Constraint(lambda x: x > 0, v))
"""
import z3
import abc
from loguru import logger
from abc import ABC, abstractmethod

from typing import Callable

from .pgraph import (
    ProvGraph, CallNode, VarNode, StateNode, provenance_graph_of,
    value_flows as _value_flows, happened as _happened,
    _free_vars,
)
from anchor.plan.plan import Plan
from anchor.plan.transition import Var
from anchor import RESULT_VAR_NAME

# Environment: maps bound names to CallNode or VarNode instances
Env = dict[str, CallNode | VarNode]


# ---------------------------------------------------------------------------
# Quantified identifiers
# ---------------------------------------------------------------------------

class QCall:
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
    def resolve_expr(self, pgraph: ProvGraph, env: Env, side_cond: list[z3.BoolRef], extra_ctx: dict[int, z3.ExprRef] = {}) -> z3.ExprRef:
        """Resolve to the z3 symbolic expression (for constraint analysis).

        For simple Var references: the state-qualified z3 symbolic constant.
        For expressions: the expression with state-qualified free variables.
        extra_ctx tracks variables created for action results after each transition.
        """
        ...

    @abstractmethod
    def describe(self) -> str:
        ...


class QVar(VarRef):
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

    def resolve_expr(self, pgraph: ProvGraph, env: Env,
                     side_cond: list[z3.BoolRef],
                     extra_ctx: dict[int, z3.ExprRef] = {}) -> z3.ExprRef:  # noqa: ARG002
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

    def __init__(self, qcall: QCall, index: int):
        self.qcall = qcall
        self.index = index

    def _get_arg_and_state(self, env: Env) -> tuple:
        """Return (arg, src_state_label) for the input argument."""
        call = env[self.qcall.name]
        return call.transition.args[self.index], call.src.label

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

    def resolve_expr(self, pgraph: ProvGraph, env: Env, side_cond: list[z3.BoolRef],
                     extra_ctx: dict[int, z3.ExprRef] = {}) -> z3.ExprRef:
        call = env[self.qcall.name]
        arg = call.transition.args[self.index]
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
        return [pgraph.vnode_of(vname, call.dst.label) for vname in call.written_vars()]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:
        call = env[self.qcall.name]
        return [pgraph.get_var_node(vname, call.dst.label) for vname in call.written_vars()]

    def resolve_expr(self, pgraph: ProvGraph, env: Env, side_cond: list[z3.BoolRef],
                     extra_ctx: dict[int, z3.ExprRef] = {}) -> z3.ExprRef:
        # when reasoning with SMT, this should be exactly the $__result__
        # we create a new variable representing the output and add a side condition
        # using the call's postcondition
        call: CallNode = env[self.qcall.name]
        if call._id in extra_ctx:
            return extra_ctx[call._id]
        plan = pgraph.plan
        contract = plan.contracts.get(call.transition.action, None)
        if not contract:
            raise ValueError(f"No contract found for action {call.transition.action!r} at transition {call.src.label}--{call.transition.action}-->{call.dst.label}")
        result_var = z3.FreshConst(contract.result.sort(), prefix=f"{self.qcall.name}_result")
        substs = [
            (param, pgraph.get_var_node(name, call.src.label).z3_var)
            for param, name in zip(contract.params, call.transition.args)
            if isinstance(name, Var)
        ] + [
            (contract.result, result_var)
        ]
        side_cond.append(z3.substitute(contract.post, substs))
        extra_ctx[call._id] = result_var
        return result_var

    def describe(self) -> str:
        return f"output({self.qcall.name}, {self.var_name!r})"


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
    def check(self, pgraph: ProvGraph, env: Env) -> bool:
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

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        calls = [
            c for c in pgraph.ctx._call_by_id.values()
            if c.transition.action == self.qcall.action
        ]
        for c in calls:
            if not _is_reachable(c, pgraph):
                continue
            new_env = {**env, self.qcall.name: c}
            if not self.body.check(pgraph, new_env):
                logger.warning(
                    f"[Spec] ForAll {self.qcall.name}:{self.qcall.action!r} "
                    f"failed at {c.src.label}--{c.transition.action}-->{c.dst.label}"
                )
                return False
        return True

    def describe(self) -> str:
        return f"\u2200 {self.qcall.name}:{self.qcall.action!r}. {self.body.describe()}"


class ExistsCall(Spec):
    def __init__(self, qcall: QCall, *, body: 'Spec'):
        self.qcall = qcall
        self.body = body

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        calls = pgraph.ctx._call_by_action.get(self.qcall.action, [])
        for c in calls:
            new_env = {**env, self.qcall.name: c}
            if self.body.check(pgraph, new_env):
                return True
        return False

    def describe(self) -> str:
        return f"\u2203 {self.qcall.name}:{self.qcall.action!r}. {self.body.describe()}"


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

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        for vn in pgraph.ctx._var_by_id.values():
            if not _is_state_reachable(vn.at_state, pgraph):
                continue
            new_env = {**env, self.qvar.name: vn}
            if self.where is not None and not self.where.check(pgraph, new_env):
                continue
            if not self.body.check(pgraph, new_env):
                logger.warning(
                    f"[Spec] ForAllVar {self.qvar.name} failed at {vn.name}"
                )
                return False
        return True

    def describe(self) -> str:
        w = f" | {self.where.describe()}" if self.where else ""
        return f"\u2200var {self.qvar.name}{w}. {self.body.describe()}"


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

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        for vn in pgraph.ctx._var_by_id.values():
            new_env = {**env, self.qvar.name: vn}
            if self.where is not None and not self.where.check(pgraph, new_env):
                continue
            if self.body.check(pgraph, new_env):
                return True
        return False

    def describe(self) -> str:
        w = f" | {self.where.describe()}" if self.where else ""
        return f"\u2203var {self.qvar.name}{w}. {self.body.describe()}"


# -- Logical connectives ----------------------------------------------------

class And(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        return all(c.check(pgraph, env) for c in self.children)

    def describe(self) -> str:
        return "(" + " \u2227 ".join(c.describe() for c in self.children) + ")"


class Or(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        return any(c.check(pgraph, env) for c in self.children)

    def describe(self) -> str:
        return "(" + " \u2228 ".join(c.describe() for c in self.children) + ")"


class Not(Spec):
    def __init__(self, child: Spec):
        self.child = child

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        return not self.child.check(pgraph, env)

    def describe(self) -> str:
        return f"\u00ac{self.child.describe()}"


class Implies(Spec):
    def __init__(self, premise: Spec, conclusion: Spec):
        self.premise = premise
        self.conclusion = conclusion

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        if not self.premise.check(pgraph, env):
            return True  # vacuously true
        return self.conclusion.check(pgraph, env)

    def describe(self) -> str:
        return f"({self.premise.describe()} \u21d2 {self.conclusion.describe()})"


# -- Predicates -------------------------------------------------------------

class HappensBefore(Spec):
    """Action of *before* must have executed before *after* fires.

    Checks ``Happened(after.src._id, before.action, d=0)`` via the
    fixedpoint solver -- i.e., the before-action reached the after-call's
    source state through an acyclic (forward-edge-only) derivation.
    """

    def __init__(self, before: QCall, after: QCall):
        self.before = before
        self.after = after

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        before_call = env[self.before.name]
        after_call = env[self.after.name]
        return _happened(after_call.src._id, before_call._id, pgraph, depth=0)

    def describe(self) -> str:
        return f"happens_before({self.before.name}, {self.after.name})"


class DataFlows(Spec):
    """Data flows from *from_ref* to *to_ref* through the provenance graph.

    When either reference resolves to multiple variables (e.g. an
    expression input with several free variables), data is considered
    to flow if it flows from **any** source variable to **any**
    destination variable.
    """

    def __init__(self, from_ref: VarRef, to_ref: VarRef):
        self.from_ref = from_ref
        self.to_ref = to_ref

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
        srcs = self.from_ref.resolve_all(pgraph, env)
        dsts = self.to_ref.resolve_all(pgraph, env)
        return any(
            _value_flows(src, dst, pgraph)
            for src in srcs
            for dst in dsts
        )

    def describe(self) -> str:
        return f"data_flows({self.from_ref.describe()} ~> {self.to_ref.describe()})"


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

    def check(self, pgraph: ProvGraph, env: Env) -> bool:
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cache_reachability(func) -> Callable[[StateNode, ProvGraph], bool]:
    cache = {}
    def wrapper(s: StateNode, pgraph: ProvGraph) -> bool:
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


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------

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


def ForAll(q: QCall | QVar, *, body: Spec) -> Spec:
        if not isinstance(q, (QCall, QVar)):
            raise TypeError(f"ForAll quantifier must target QCall or QVar, got {type(q).__name__}")
        if isinstance(q, QCall):
            return ForallCall(q, body=body)
        else:
            return ForAllVar(q, body=body)


def Exists(q: QCall | QVar, *, body: Spec) -> Spec:
    """Existential quantification over call nodes performing *qcall.action*."""
    if not isinstance(q, (QCall, QVar)):
        raise TypeError(f"Exists quantifier must target QCall or QVar, got {type(q).__name__}")
    if isinstance(q, QCall):
        return ExistsCall(q, body=body)
    else:
        return ExistsVar(q, body=body)