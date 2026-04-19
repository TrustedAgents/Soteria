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

from soteria.plan.plan import Plan

from .pgraph import (
    ProvGraph, CallNode, VarNode, StateNode,
    value_flows as _value_flows, happened as _happened,
    _free_vars, SolverTimeoutError,
)
from soteria.plan.transition import Var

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

    def before(self) -> 'StateRef':
        return Before(self)

    def after(self) -> 'StateRef':
        return After(self)

    def __repr__(self) -> str:
        return f"QCall({self.name!r}, action={self.action!r})"
    

class StateRef(ABC):
    @abstractmethod
    def get_state_label(self, env: Env) -> str:
        ...
    

class QState(Quantifier, StateRef):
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
    
    def get_state_label(self, env: Env) -> str:
        state: StateNode = env[self.name]
        return state.label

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

    def __init__(self, name: str, sort: str | z3.SortRef | type):
        self.name = name
        self.sort = sort
        self.z3_sort = sort if isinstance(sort, z3.SortRef) else None

    def _get_vn(self, env: Env) -> VarNode:
        vn = env[self.name]
        if not isinstance(vn, VarNode):
            raise TypeError(
                f"QVar({self.name!r}) expected a VarNode binding, "
                f"got {type(vn).__name__}"
            )
        return vn
    
    def resolve_sort(self, plan: Plan) -> z3.SortRef:
        if self.z3_sort is not None:
            return self.z3_sort
        if isinstance(self.sort, str):
            self.z3_sort = plan.sort_ctx[self.sort]
            return self.z3_sort
        if isinstance(self.sort, type):
            self.z3_sort = plan.tool_registry.typing_ctx[self.sort]
            return self.z3_sort
        logger.error(f"Unsupported sort type for QVar {self.name!r}: {self.sort!r}")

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

    @staticmethod
    def _effective_args(transition) -> tuple:
        """Return the effective argument list for a transition.

        For foreach transitions, args live in foreach_spec.args_template
        (transition.args is empty).  For all others, use transition.args.
        """
        if transition.foreach_spec is not None:
            return tuple(transition.foreach_spec.args_template)
        return transition.args

    def _get_arg_and_state(self, env: Env) -> tuple:
        """Return (arg, src_state_label) for the input argument."""
        call = env[self.qcall.name]
        idx = self._arg_index or self._get_arg_index(call, self.index)
        args = self._effective_args(call.transition)
        return args[idx], call.src.label

    def _is_foreach_elem_var(self, arg, transition) -> bool:
        """True if *arg* is the bound element variable of a foreach."""
        return (
            transition.foreach_spec is not None
            and isinstance(arg, Var)
            and arg.name == transition.foreach_spec.elem_var
        )

    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:
        arg, state = self._get_arg_and_state(env)
        call = env[self.qcall.name]
        if self._is_foreach_elem_var(arg, call.transition):
            # Foreach elem_var draws from the list — resolve to the
            # list expression's free variables (matching pgraph).
            fs = call.transition.foreach_spec
            return [
                pgraph.vnode_of(name, state)
                for name in _free_vars(fs.list_expr)
                if pgraph.has_var(name, state)
            ]
        if isinstance(arg, Var):
            return [pgraph.vnode_of(arg.name, state)]
        return [pgraph.vnode_of(name, state) for name in _free_vars(arg)]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:
        arg, state = self._get_arg_and_state(env)
        call = env[self.qcall.name]
        if self._is_foreach_elem_var(arg, call.transition):
            fs = call.transition.foreach_spec
            return [
                pgraph.get_var_node(name, state)
                for name in _free_vars(fs.list_expr)
                if pgraph.has_var(name, state)
            ]
        if isinstance(arg, Var):
            return [pgraph.get_var_node(arg.name, state)]
        return [pgraph.get_var_node(name, state) for name in _free_vars(arg)]

    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:
        call = env[self.qcall.name]
        idx = self._arg_index or self._get_arg_index(call, self.index)
        args = self._effective_args(call.transition)
        arg = args[idx]
        state = call.src.label
        if self._is_foreach_elem_var(arg, call.transition):
            # Foreach elem_var: resolve to the list expression with
            # free variables qualified to the source state.
            fs = call.transition.foreach_spec
            expr = fs.list_expr
            for name in _free_vars(expr):
                if pgraph.has_var(name, state):
                    vn = pgraph.get_var_node(name, state)
                    orig_var = z3.Const(name, vn._z3_type)
                    expr = z3.substitute(expr, (orig_var, vn.z3_var))
            return expr
        if isinstance(arg, Var):
            return pgraph.get_var_node(arg.name, state).z3_var
        # Substitute free vars with state-qualified z3 vars
        expr = arg
        for v in _free_vars(expr):
            if not pgraph.has_var(v, state):
                raise ValueError(f"Free variable {v!r} not found in provenance graph at state {state!r}")
        for name in _free_vars(expr):
            vn = pgraph.get_var_node(name, state)
            orig_var = z3.Const(name, vn._z3_type)
            expr = z3.substitute(expr, (orig_var, vn.z3_var))
        return expr

    def _get_arg_index(self, call: CallNode, index: int | str) -> int:
        if isinstance(index, int):
            self._arg_index = index
            return index

        for i, param in enumerate(call.transition.contract.params):
            if param.decl().name() == index:
                self._arg_index = i
                return i
        from soteria.utils.exceptions import UnrecoverableError
        logger.error(f"[Verify] InputOf index {index!r} not found in contract parameters for action {call.transition.action!r}")
        raise UnrecoverableError(f"InputOf index {index!r} not found in contract parameters for action {call.transition.action!r}")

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
        call: CallNode = env[self.qcall.name]
        return pgraph.get_var_node(call.transition.result_var_name(), call.dst.label).z3_var

    def at(self, state_label: str | QState) -> 'VarAt':
        return VarAt(self, state_label)

    def describe(self) -> str:
        return f"output({self.qcall.name})"

class Before(StateRef):
    def __init__(self, qcall: QCall):
        self.qcall = qcall

    def get_state_label(self, env: Env) -> str:
        call = env[self.qcall.name]
        return call.src.label

    def describe(self) -> str:
        return f"before({self.qcall.name})"
    
    def __repr__(self) -> str:
        return f"Before({self.qcall.name!r})"

class After(StateRef):
    def __init__(self, qcall: QCall):
        self.qcall = qcall

    def get_state_label(self, env: Env) -> str:
        call = env[self.qcall.name]
        return call.dst.label

    def describe(self) -> str:
        return f"after({self.qcall.name})"
    
    def __repr__(self) -> str:
        return f"After({self.qcall.name!r})"


class VarAt(VarRef):
    """An arbitrary variable at a fixed state (not bound to a quantifier)."""

    def __init__(self, var_name: str | OutputOf, state_label: str | StateRef):
        self.var_name = var_name
        self.state_label = state_label

    def resolve_all(self, pgraph: ProvGraph, env: Env) -> list[z3.DatatypeRef]:  # noqa: ARG002
        var = self.resolve_var(pgraph, env)
        return [pgraph.vnode_of(var, self.resolve_state(env))]

    def resolve_var_nodes(self, pgraph: ProvGraph, env: Env) -> list[VarNode]:  # noqa: ARG002
        var = self.resolve_var(pgraph, env)
        return [var]

    def resolve_expr(self, pgraph: ProvGraph, env: Env) -> z3.ExprRef:  # noqa: ARG002
        var = self.resolve_var(pgraph, env)
        return var.z3_var

    def resolve_state(self, env: Env) -> str:
        if isinstance(self.state_label, StateRef):
            return self.state_label.get_state_label(env)
        return self.state_label
    
    def resolve_var(self, pgraph: ProvGraph, env: Env) -> VarNode:
        if isinstance(self.var_name, OutputOf):
            call = env[self.var_name.qcall.name]
            var_name = call.transition.result_var_name()
        else:
            var_name = self.var_name
        return pgraph.get_var_node(var_name, self.resolve_state(env))

    def describe(self) -> str:
        return f"{self.var_name}@{self.state_label}" if isinstance(self.var_name, str) else f"{self.var_name.describe()}@{self.state_label}"
    
# class Project(VarRef): ...
# class Index(VarRef): ...


# ---------------------------------------------------------------------------
# Spec AST
# ---------------------------------------------------------------------------

class Spec(ABC):
    """Base class for specification predicates."""

    @abstractmethod
    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        """Evaluate this spec under *env*.  Returns None iff the spec holds. Returns an error message if it fails."""
        ...

    @abstractmethod
    def describe(self, raw: bool = False) -> str:
        """Human-readable representation."""
        ...

    @abstractmethod
    def raw_formula(self) -> str:
        """A raw string representation of the underlying logical formula, for debugging."""
        ...

    @abstractmethod
    def fix(self) -> str:
        """Return a string describing how to fix the plan when this spec fails."""
        ...

    def to_z3_pred(
        self, pgraph: ProvGraph, env: Env, proof_cache: dict
    ) -> tuple[z3.BoolRef, list[z3.BoolRef]] | None:
        """Extract ``(predicate, assumptions)`` for joint SMT checking.

        Returns ``None`` when this spec cannot be expressed as a single z3
        formula (e.g. purely structural checks like ``HappensBefore``).
        Used by ``Or`` to check the disjunction of its children jointly,
        avoiding the convexity assumption that individual checking requires.
        """
        return None


# -- Quantifiers ------------------------------------------------------------

# Env key: set of qcall names that are bound by ForAll to foreach call
# nodes.  Constraint._resolve uses this to determine quantifier direction:
#   - ForAll-bound foreach vars → universal (ForAll) lifting
#   - Exists-bound foreach vars → existential (Exists) lifting
# No structural filtering is applied at ExistsCall — all call nodes
# (direct and foreach) are considered as candidates.  Z3 determines
# validity via the quantified formula.
_FORALL_FOREACH_QCALLS = "__forall_foreach_qcalls__"


class ForallCall(Spec):
    def __init__(self, qcall: QCall, *, body: 'Spec', fix: str, desc: str | None = None):
        self.qcall = qcall
        self.body = body
        self.desc = desc
        self.fix_prompt = fix

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        calls = pgraph.ctx._call_by_action.get(self.qcall.action, [])
        if len(calls) == 0:
            return None
        for c in calls:
            if not _is_reachable(c, pgraph):
                continue
            new_env = {**env, self.qcall.name: c}
            if c.transition.foreach_spec is not None:
                qcalls = set(env.get(_FORALL_FOREACH_QCALLS, set()))
                qcalls.add(self.qcall.name)
                new_env[_FORALL_FOREACH_QCALLS] = qcalls
            err = self.body.check(pgraph, new_env, proof_cache)
            if err is not None:
                binding = f"{c.src.label}--{c.transition.action}-->{c.dst.label}"
                logger.warning(
                    f"[Spec] ForAll {self.qcall.name}:{self.qcall.action!r} "
                    f"failed at {binding}"
                )
                return f"`{self.describe()}` (forall {self.qcall.name}:{self.qcall.action}) failed at {binding}: {err}"
        return None
    
    def to_z3_pred(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> tuple[z3.BoolRef, list[z3.BoolRef]] | None:
        """Extract z3 predicate as conjunction of all instantiations.

        For each matching call node, extract the body's z3 predicate.
        Returns the conjunction (reflecting the universal: *every* binding
        must satisfy the body).  If any binding cannot be extracted,
        returns ``None`` to fall back to the per-binding ``check`` path.
        """
        calls = pgraph.ctx._call_by_action.get(self.qcall.action, [])
        if not calls:
            # Vacuously true — no instances to check.
            return (z3.BoolVal(True), [])
        preds: list[z3.BoolRef] = []
        all_assumptions: list[z3.BoolRef] = []
        seen_formula: set[int] = set()
        for c in calls:
            if not _is_reachable(c, pgraph):
                continue
            new_env = {**env, self.qcall.name: c}
            if c.transition.foreach_spec is not None:
                qcalls = set(env.get(_FORALL_FOREACH_QCALLS, set()))
                qcalls.add(self.qcall.name)
                new_env[_FORALL_FOREACH_QCALLS] = qcalls
            result = self.body.to_z3_pred(pgraph, new_env, proof_cache)
            if result is None:
                # Cannot extract z3 pred for this binding — fall back.
                return None
            pred, assumptions = result
            preds.append(pred)
            for a in assumptions:
                a = z3.simplify(a)
                if a.get_id() not in seen_formula:
                    all_assumptions.append(a)
                    seen_formula.add(a.get_id())
        if not preds:
            return (z3.BoolVal(True), [])
        conjunction = z3.And(*preds) if len(preds) > 1 else preds[0]
        return (conjunction, all_assumptions)

    def describe(self) -> str:
        return self.desc or f"∀ {self.qcall.name}:{self.qcall.action!r}. {self.body.describe()}"

    def raw_formula(self) -> str:
        return f"forall {self.qcall.name}:{self.qcall.action}. ({self.body.raw_formula()})"

    def fix(self) -> str:
        return self.fix_prompt


class ExistsCall(Spec):
    def __init__(self, qcall: QCall, *, body: 'Spec', fix: str, desc: str | None = None):
        self.qcall = qcall
        self.body = body
        self.desc = desc
        self.fix_prompt = fix

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        calls = pgraph.ctx._call_by_action.get(self.qcall.action, [])
        if len(calls) == 0:
            return f"no call to '{self.qcall.action}' found in plan"
        last_err = None
        for c in calls:
            new_env = {**env, self.qcall.name: c}
            last_err = self.body.check(pgraph, new_env, proof_cache)
            if last_err is None:
                return None
        z3_preds: list[z3.BoolRef] = []
        all_assumptions: list[z3.BoolRef] = []
        seen_formula = set()
        for c in calls:
            new_env = {**env, self.qcall.name: c}
            result = self.body.to_z3_pred(pgraph, new_env, proof_cache)
            if result is not None:
                pred, assumptions = result
                z3_preds.append(pred)
                for a in assumptions:
                    a = z3.simplify(a)
                    if a.get_id() not in seen_formula:
                        all_assumptions.append(a)
                        seen_formula.add(a.get_id())
        if z3_preds:
            disjunction = z3.Or(*z3_preds) if len(z3_preds) > 1 else z3_preds[0]
            with pgraph.begin_scope(f"[Spec] ExistsCall {self.qcall.name} (joint disjunction)"):
                for a in all_assumptions:
                    pgraph._solver.add(a)
                if pgraph._solver.check() == z3.unsat:
                    logger.warning(f"[Spec] Assumptions UNSAT in ExistsCall joint check for {self.qcall.name}")
                    return f"no satisfying binding for `{self.describe()}` (∃ {self.qcall.name}:{self.qcall.action}) (assumptions UNSAT)"
                pgraph._solver.add(z3.Not(disjunction))
                if pgraph._solver.check() == z3.unsat:
                    return None  # proved by joint disjunction
        bindings = ", ".join(f"{c.src.label}→{c.dst.label}" for c in calls)
        return f"`{self.describe()}`, tried transitions: {bindings}"

    def to_z3_pred(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> tuple[z3.BoolRef, list[z3.BoolRef]] | None:
        """Extract z3 predicate over all bindings where structural checks pass.

        For each matching call node, try to extract the body's z3 predicate.
        Returns the disjunction of all successfully extracted predicates
        (reflecting the existential: *some* binding must satisfy the body).
        """
        calls = pgraph.ctx._call_by_action.get(self.qcall.action, [])
        preds: list[z3.BoolRef] = []
        all_assumptions: list[z3.BoolRef] = []
        for c in calls:
            new_env = {**env, self.qcall.name: c}
            result = self.body.to_z3_pred(pgraph, new_env, proof_cache)
            if result is not None:
                pred, assumptions = result
                preds.append(pred)
                all_assumptions.extend(assumptions)
        if not preds:
            return None
        return (z3.Or(*preds) if len(preds) > 1 else preds[0], all_assumptions)

    def describe(self) -> str:
        return self.desc or f"∃ {self.qcall.name}:{self.qcall.action!r}. {self.body.describe()}"

    def raw_formula(self) -> str:
        return f"exists {self.qcall.name}:{self.qcall.action}. ({self.body.raw_formula()})"
    
    def fix(self) -> str:
        return self.fix_prompt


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

    def __init__(self, qvar: QVar, *, body: 'Spec', fix: str, where: 'Spec | None' = None, desc: str | None = None):
        self.qvar = qvar
        self.body = body
        self.fix_prompt = fix
        self.where = where
        self.desc = desc

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        sort = self.qvar.resolve_sort(pgraph.plan)
        for vn in pgraph.ctx._var_by_id.values():
            if not _is_state_reachable(vn.at_state, pgraph):
                continue
            if vn._z3_type != sort:
                continue
            new_env = {**env, self.qvar.name: vn}
            if self.where is not None and self.where.check(pgraph, new_env, proof_cache) is not None:
                continue
            err = self.body.check(pgraph, new_env, proof_cache)
            if err is not None:
                return f"`{self.describe()}` failed at {vn.var_label}@{vn.at_state.label}: {err}"
        return None

    def describe(self) -> str:
        w = f" | {self.where.describe()}" if self.where else ""
        return self.desc or f"∀var {self.qvar.name}{w}. {self.body.describe()}"

    def raw_formula(self) -> str:
        w = f" | {self.where.raw_formula()}" if self.where else ""
        return f"forall {self.qvar.name}:{self.qvar.sort}{w}. ({self.body.raw_formula()})"

    def fix(self) -> str:
        return self.fix_prompt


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

    def __init__(self, qvar: QVar, *, body: 'Spec', fix: str, where: 'Spec | None' = None, desc: str | None = None):
        self.qvar = qvar
        self.body = body
        self.fix_prompt = fix
        self.where = where
        self.desc = desc

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        sort = self.qvar.resolve_sort(pgraph.plan)
        last_err = None
        for vn in pgraph.ctx._var_by_id.values():
            if not _is_state_reachable(vn.at_state, pgraph):
                continue
            if vn._z3_type != sort:
                continue
            new_env = {**env, self.qvar.name: vn}
            if self.where is not None and self.where.check(pgraph, new_env, proof_cache) is not None:
                continue
            last_err = self.body.check(pgraph, new_env, proof_cache)
            if last_err is None:
                return None
        if last_err is not None:
            return f"`{self.describe()}` failed: {last_err}"
        return f"`{self.describe()}` failed: no variable of sort {self.qvar.sort} matches"

    def describe(self) -> str:
        w = f" | {self.where.describe()}" if self.where else ""
        return self.desc or f"∃var {self.qvar.name}{w}. {self.body.describe()}"

    def raw_formula(self) -> str:
        w = f" | {self.where.raw_formula()}" if self.where else ""
        return f"exists {self.qvar.name}:{self.qvar.sort}{w}. ({self.body.raw_formula()})"

    def fix(self) -> str:
        return self.fix_prompt

class ForAllState(Spec):
    def __init__(self, qstate: QState, *, body: 'Spec', fix: str, desc: str | None = None):
        self.qstate = qstate
        self.body = body
        self.fix_prompt = fix
        self.desc = desc

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        for s in pgraph.ctx._state_by_id.values():
            if not _is_state_reachable(s, pgraph):
                continue
            new_env = {**env, self.qstate.name: s}
            err = self.body.check(pgraph, new_env, proof_cache)
            if err is not None:
                return f"`{self.describe()}` failed at state {s.label}: {err}"
        return None

    def describe(self) -> str:
        return self.desc or f"∀state {self.qstate.name}. {self.body.describe()}"

    def raw_formula(self) -> str:
        return f"forall_state {self.qstate.name}. ({self.body.raw_formula()})"

    def fix(self) -> str:
        return self.fix_prompt

class ExistsState(Spec):
    def __init__(self, qstate: QState, *, body: 'Spec', fix: str, desc: str | None = None):
        self.qstate = qstate
        self.body = body
        self.fix_prompt = fix
        self.desc = desc

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        last_err = None
        for s in pgraph.ctx._state_by_id.values():
            new_env = {**env, self.qstate.name: s}
            last_err = self.body.check(pgraph, new_env, proof_cache)
            if last_err is None:
                return None
        return f"`{self.describe()}` failed: {last_err}"

    def describe(self) -> str:
        return self.desc or f"∃state {self.qstate.name}. {self.body.describe()}"

    def raw_formula(self) -> str:
        return f"exists_state {self.qstate.name}. ({self.body.raw_formula()})"

    def fix(self) -> str:
        return self.fix_prompt

# -- Logical connectives ----------------------------------------------------

class And(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        for c in self.children:
            err = c.check(pgraph, env, proof_cache)
            if err is not None:
                return err
        return None

    def to_z3_pred(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> tuple[z3.BoolRef, list[z3.BoolRef]] | None:
        preds: list[z3.BoolRef] = []
        all_assumptions: list[z3.BoolRef] = []
        for child in self.children:
            result = child.to_z3_pred(pgraph, env, proof_cache)
            if result is not None:
                pred, assumptions = result
                preds.append(pred)
                all_assumptions.extend(assumptions)
            else:
                # Structural child — check it directly.
                # If it fails, the whole And is false.
                if child.check(pgraph, env, proof_cache) is not None:
                    return None
        if not preds:
            return (z3.BoolVal(True), [])
        return (z3.And(*preds) if len(preds) > 1 else preds[0], all_assumptions)

    def describe(self) -> str:
        return "(" + " ∧ ".join(c.describe() for c in self.children) + ")"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        fixes = [c.fix() for c in self.children]
        return "All of the following must hold:\n" + "\n".join(f"- {f}" for f in fixes)


class Or(Spec):
    def __init__(self, *children: Spec):
        self.children = children

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        # Collect z3 predicates from children that support it;
        # check non-z3 (structural) children individually.
        z3_preds: list[z3.BoolRef] = []
        all_assumptions: list[z3.BoolRef] = []
        child_errors: list[str] = []
        for c in self.children:
            result = c.to_z3_pred(pgraph, env, proof_cache)
            if result is not None:
                pred, assumptions = result
                z3_preds.append(pred)
                all_assumptions.extend(assumptions)
            else:
                # Purely structural child — check individually.
                err = c.check(pgraph, env, proof_cache)
                if err is None:
                    return None
                child_errors.append(err)

        if not z3_preds:
            return f"all disjuncts failed: {'; '.join(child_errors)}"

        # Check the disjunction jointly: assumptions ∧ ¬(P₁ ∨ … ∨ Pₙ) is UNSAT
        # This avoids the convexity assumption that individual checking requires.
        disjunction = z3.Or(*z3_preds) if len(z3_preds) > 1 else z3_preds[0]

        with pgraph.begin_scope("[Spec] Or (joint disjunction)"):
            for a in all_assumptions:
                pgraph._solver.add(a)
            if pgraph._solver.check() == z3.unsat:
                logger.warning("[Spec] Assumptions are UNSAT in Or disjunction check")
                return "Or: assumptions are UNSAT"
            pgraph._solver.add(z3.Not(disjunction))
            if pgraph._solver.check() == z3.unsat:
                return None
        return f"no disjunct holds: {'; '.join(child_errors)}" if child_errors else "no disjunct holds"

    def to_z3_pred(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> tuple[z3.BoolRef, list[z3.BoolRef]] | None:
        preds: list[z3.BoolRef] = []
        all_assumptions: list[z3.BoolRef] = []
        for child in self.children:
            result = child.to_z3_pred(pgraph, env, proof_cache)
            if result is not None:
                pred, assumptions = result
                preds.append(pred)
                all_assumptions.extend(assumptions)
            else:
                # If any child can't be expressed as z3, we can't
                # represent the whole Or as a z3 formula.
                return None
        if not preds:
            return None
        return (z3.Or(*preds) if len(preds) > 1 else preds[0], all_assumptions)

    def describe(self) -> str:
        return "(" + " ∨ ".join(c.describe() for c in self.children) + ")"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        fixes = [c.fix() for c in self.children]
        return "At least one of the following must hold:\n" + "\n".join(f"- {f}" for f in fixes)


class Not(Spec):
    def __init__(self, child: Spec):
        self.child = child

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        err = self.child.check(pgraph, env, proof_cache)
        if err is not None:
            return None  # child failed => Not succeeds
        return f"negation failed: `{self.child.describe()}` unexpectedly holds"

    def describe(self) -> str:
        return f"\u00ac{self.child.describe()}"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"The following must NOT hold: {self.child.describe()}. Ensure that `{self.child.describe()}` is violated."


class Implies(Spec):
    def __init__(self, premise: Spec, conclusion: Spec):
        self.premise = premise
        self.conclusion = conclusion

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        if self.premise.check(pgraph, env, proof_cache) is not None:
            return None  # premise doesn't hold => vacuously true
        err = self.conclusion.check(pgraph, env, proof_cache)
        if err is not None:
            return f"premise {self.premise.describe()} holds but conclusion fails: {err}"
        return None

    def describe(self) -> str:
        return f"({self.premise.describe()} ⇒ {self.conclusion.describe()})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"When `{self.premise.describe()}` holds, the following must also hold: {self.conclusion.fix()}"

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

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        before_call = env[self.before.name]
        after_call = env[self.after.name]
        try:
            if (after_call.src._id, before_call._id) in proof_cache[HappensBefore]:
                ok = proof_cache[HappensBefore][(after_call.src._id, before_call._id)]
            else:
                ok = _happened(after_call.src._id, before_call._id, pgraph, depth=0 if not self.cyclic else 1)
                proof_cache[HappensBefore][(after_call.src._id, before_call._id)] = ok
        except SolverTimeoutError as e:
            return (
                f"Solver timeout while checking whether '{self.before.action}' "
                f"happens before '{self.after.action}': {e}\n"
                f"Fix: the plan has too many states or transitions for the "
                f"solver to verify execution order. Reduce the number of "
                f"states by merging sequential operations or wrapping groups "
                f"of related steps in a sub-plan."
            )
        if ok:
            return None
        return (f"'{self.before.action}' at {before_call.src.label}→{before_call.dst.label} "
                f"does not happen before '{self.after.action}' at {after_call.src.label}→{after_call.dst.label}")

    def describe(self) -> str:
        return f"({self.before.name} ≺ {self.after.name})"
    
    def raw_formula(self) -> str:
        return f"Happens-before({self.before.name}, {self.after.name})"

    def fix(self) -> str:
        return f"Ensure that action '{self.before.action}' occurs before action '{self.after.action}' in the plan from a feasible path."

class SameCall(Spec):
    """The two QCalls refer to the same call node instance."""
    def __init__(self, call1: QCall, call2: QCall):
        self.call1 = call1
        self.call2 = call2

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        c1 = env[self.call1.name]
        c2 = env[self.call2.name]
        if c1._id == c2._id:
            return None
        return (f"{self.call1.name} ({c1.transition.action} at {c1.src.label}→{c1.dst.label}) "
                f"and {self.call2.name} ({c2.transition.action} at {c2.src.label}→{c2.dst.label}) are different calls")

    def describe(self) -> str:
        return f"SameCall({self.call1.name}, {self.call2.name})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that '{self.call1.name}' and '{self.call2.name}' refer to the same call instance."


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

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        srcs = self.from_ref.resolve_all(pgraph, env)
        dsts = self.to_ref.resolve_all(pgraph, env)
        cache = proof_cache[ValueFlows]
        try:
            for src in srcs:
                for dst in dsts:
                    if (src.get_id(), dst.get_id()) in cache:
                        if cache[(src.get_id(), dst.get_id())]:
                            return None
                    else:
                        cache[(src.get_id(), dst.get_id())] = _value_flows(src, dst, pgraph)
                        if cache[(src.get_id(), dst.get_id())]:
                            return None
        except SolverTimeoutError as e:
            return (
                f"Solver timeout while checking data flow from "
                f"{self.from_ref.describe()} to {self.to_ref.describe()}: {e}\n"
                f"Fix: the plan has too many variables or states for the solver "
                f"to trace data provenance. Reduce the number of variables "
                f"carried between states — wrap groups of related operations "
                f"in a sub-plan so intermediate variables don't leak into the "
                f"parent plan. Also ensure that values passed to tool calls "
                f"are directly derived from prior tool outputs (use variable "
                f"assignments, not re-inference via llm_eval)."
            )
        return f"no data flow from {self.from_ref.describe()} to {self.to_ref.describe()}"

    def describe(self) -> str:
        return f"Flows({self.from_ref.describe()} ~> {self.to_ref.describe()})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that data flows from {self.from_ref.describe()} to {self.to_ref.describe()}. Pass the value produced at {self.from_ref.describe()} as an argument to {self.to_ref.describe()}."

class IsInputOf(Spec):
    """The variable reference is an input to the given call."""
    def __init__(self, var_ref: VarRef, call: QCall):
        self.var_ref = var_ref
        self.call = call

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        call = env[self.call.name]
        cache = proof_cache[IsInputOf]

        var_nodes = self.var_ref.resolve_var_nodes(pgraph, env)
        call_id = call._id

        for vn in var_nodes:
            key = (vn._id, call_id)
            if key not in cache:
                cache[key] = pgraph._uses(vn._id, call_id)
            if cache[key]:
                return None
        return f"{self.var_ref.describe()} is not an input of {call.transition.action} at {call.src.label}→{call.dst.label}"


    def describe(self) -> str:
        return f"IsInputOf({self.var_ref.describe()}, {self.call.name})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that {self.var_ref.describe()} is used as an input to action '{self.call.action}'."

class IsOutputOf(Spec):
    """The variable reference is an output of the given call."""
    def __init__(self, var_ref: VarRef, call: QCall):
        self.var_ref = var_ref
        self.call = call

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        call: CallNode = env[self.call.name]
        result_var_node = pgraph.get_var_node(call.transition.result_var_name(), call.dst.label)
        cache = proof_cache[IsOutputOf]

        var_nodes = self.var_ref.resolve_var_nodes(pgraph, env)
        call_id = call._id

        try:
            for vn in var_nodes:
                key = (vn._id, call_id)
                if key not in cache:
                    cache[key] = (
                        pgraph._defines(vn._id, call_id)
                        or pgraph._flows(result_var_node.z3_var, vn.z3_var)[0]
                    )
                if cache[key]:
                    return None
        except SolverTimeoutError as e:
            return (
                f"Solver timeout while checking output of "
                f"{call.transition.action}: {e}\n"
                f"Fix: reduce the number of variables in the plan."
            )
        return f"{self.var_ref.describe()} is not an output of {call.transition.action} at {call.src.label}→{call.dst.label}"

    def describe(self) -> str:
        return f"IsOutputOf({self.var_ref.describe()}, {self.call.name})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that {self.var_ref.describe()} is produced as an output of action '{self.call.action}'."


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
        desc: str | None = None,
    ):
        if mode not in ("valid", "sat"):
            raise ValueError(f"mode must be 'valid' or 'sat', got {mode!r}")
        self.predicate = predicate
        self.var_refs = var_refs
        self.mode = mode
        self.desc = desc
        self._name = name

    @staticmethod
    def _is_foreach_output(ref: VarRef, env: Env) -> bool:
        """Check if *ref* resolves to the output of a foreach call."""
        out_ref = ref
        if isinstance(out_ref, VarAt):
            out_ref = out_ref.var_name
        if isinstance(out_ref, OutputOf):
            call = env.get(out_ref.qcall.name)
            if call is not None and hasattr(call, 'transition'):
                return call.transition.foreach_spec is not None
        return False

    @staticmethod
    def _is_foreach_elem_input(ref: VarRef, env: Env) -> bool:
        """Check if *ref* is an InputOf whose argument is a foreach element variable."""
        if not isinstance(ref, InputOf):
            return False
        call = env.get(ref.qcall.name)
        if call is None or not hasattr(call, 'transition'):
            return False
        t = call.transition
        if t.foreach_spec is None:
            return False
        idx = ref._arg_index or ref._get_arg_index(call, ref.index)
        args = InputOf._effective_args(t)
        arg = args[idx]
        return isinstance(arg, Var) and arg.name == t.foreach_spec.elem_var

    def _get_ref_qcall_name(self, ref: VarRef) -> str | None:
        """Return the qcall name for a VarRef, or None."""
        if isinstance(ref, InputOf):
            return ref.qcall.name
        if isinstance(ref, OutputOf):
            return ref.qcall.name
        if isinstance(ref, VarAt) and hasattr(ref, 'var_name'):
            return self._get_ref_qcall_name(ref.var_name)
        return None

    def _resolve(self, pgraph: ProvGraph, env: Env) -> tuple[z3.BoolRef, list[z3.BoolRef]]:
        """Resolve variable references and collect (predicate, assumptions).

        Foreach lifting uses the correct quantifier based on the
        enclosing spec quantifier:
        - ForAll-bound foreach vars → universal (ForAll) lifting
        - Exists-bound foreach vars → existential (Exists) lifting

        This produces VCs like:
        ``ForAll k. 0<=k<len(L) => Exists j. 0<=j<len(M) AND pred(L[k], M[j])``
        """
        from soteria.utils.z3_types import list_elems, list_len
        z3_exprs = [ref.resolve_expr(pgraph, env) for ref in self.var_refs]
        forall_qcalls = env.get(_FORALL_FOREACH_QCALLS, set())

        # Detect foreach outputs/inputs and determine quantifier direction
        # universal_indices: ForAll-bound foreach (quantified universally)
        # existential_indices: Exists-bound foreach (quantified existentially)
        universal_indices: list[tuple[int, z3.ArithRef]] = []
        existential_indices: list[tuple[int, z3.ArithRef]] = []
        lifted_exprs = list(z3_exprs)
        for idx, ref in enumerate(self.var_refs):
            if self._is_foreach_output(ref, env) or self._is_foreach_elem_input(ref, env):
                fi = z3.FreshInt(f"fe_{idx}")
                lifted_exprs[idx] = z3.Select(list_elems(z3_exprs[idx]), fi)
                qname = self._get_ref_qcall_name(ref)
                if qname in forall_qcalls:
                    universal_indices.append((idx, fi))
                else:
                    existential_indices.append((idx, fi))

        all_indices = universal_indices + existential_indices
        if all_indices:
            inner_pred = self.predicate(*lifted_exprs)

            # Build existential part: ∃ j. bounds ∧ inner_pred
            if existential_indices:
                ex_bounds = [z3.And(fi >= 0, fi < list_len(z3_exprs[oi])) for oi, fi in existential_indices]
                ex_vars = [fi for _, fi in existential_indices]
                inner_pred = z3.Exists(ex_vars, z3.And(*ex_bounds, inner_pred))

            # Wrap with universal part: ∀ k. bounds → inner_pred
            if universal_indices:
                fa_bounds = [z3.And(fi >= 0, fi < list_len(z3_exprs[oi])) for oi, fi in universal_indices]
                fa_vars = [fi for _, fi in universal_indices]
                pred = z3.ForAll(fa_vars, z3.Implies(z3.And(*fa_bounds), inner_pred))
            else:
                pred = inner_pred
        else:
            pred = self.predicate(*z3_exprs)
        assumptions: list[z3.BoolRef] = []
        seen_states: set[int] = set()
        for ref in self.var_refs:
            for vn in ref.resolve_var_nodes(pgraph, env):
                assumptions.append(vn.constraint)
                sid = vn.at_state._id
                if sid not in seen_states:
                    seen_states.add(sid)
                    assumptions.append(vn.at_state.localize(vn.at_state.path_condition))
                for vc in vn.at_state.constraints.values():
                    if vn.var_label in _free_vars(vc):
                        assumptions.append(vn.at_state.localize(vc))
        # Include transition guards from bound call nodes whose source
        # state matches a VarNode state we are already checking.  The guard
        # holds whenever the transition fires, but we only add it when the
        # variable is evaluated at the call's source state — this avoids
        # injecting contradictory guards from mutually exclusive branches.
        for node in env.values():
            if isinstance(node, CallNode) and node.src._id in seen_states:
                assumptions.append(node.src.localize(node.transition.guard))
        return pred, assumptions

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        pred, assumptions = self._resolve(pgraph, env)
        with pgraph.begin_scope(f"[Spec] Constraint: {self.describe()}"):
            for a in assumptions:
                pgraph._solver.add(a)
            # check assumption consistency
            if pgraph._solver.check() == z3.unsat:
                logger.warning(f"[Spec] Assumptions are UNSAT for {self.describe()}; Env: {env}")
                return f"constraint `{self.describe()}` has unsatisfiable assumptions (unreachable context)"
            if self.mode == "valid":
                # validity: assumptions /\ ~P is UNSAT
                pgraph._solver.add(z3.Not(pred))
                if pgraph._solver.check() == z3.unsat:
                    return None
                try:
                    model = pgraph._solver.model()
                    return f"constraint `{self.describe()}` violated by model: {model}"
                except Exception as e:
                    return f"constraint `{self.describe()}` violated"
            else:
                # satisfiability: assumptions /\ P is SAT
                pgraph._solver.add(pred)
                if pgraph._solver.check() == z3.sat:
                    return None
                return f"constraint `{self.describe()}` is unsatisfiable under current assumptions"

    def to_z3_pred(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> tuple[z3.BoolRef, list[z3.BoolRef]] | None:
        if self.mode != "valid":
            return None  # sat-mode checks can't be combined into a disjunction
        return self._resolve(pgraph, env)

    def describe(self) -> str:
        if self.desc:
            return self.desc
        if self._name:
            return self._name
        refs = ", ".join(r.describe() for r in self.var_refs)
        return f"constraint({refs})"
    
    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that the constraint `{self.describe()}` is satisfied."

class HappenedAtState(Spec):
    def __init__(self, call: QCall, state: QState):
        self.call = call
        self.state = state
    
    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        call_node = env[self.call.name]
        state_node = env[self.state.name]
        if (state_node._id, call_node._id) in proof_cache[HappenedAtState]:
            ok = proof_cache[HappenedAtState][(state_node._id, call_node._id)]
        else:
            ok = _happened(state_node._id, call_node._id, pgraph, depth=0)
            proof_cache[HappenedAtState][(state_node._id, call_node._id)] = ok
        if ok:
            return None
        return f"'{self.call.action}' has not happened at state {state_node.label}"

    def describe(self) -> str:
        return f"HappenedAtState({self.call.name}, {self.state.name})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that action '{self.call.action}' has been executed before reaching state '{self.state.name}'."

class IsAccepting(Spec):
    def __init__(self, state: QState):
        self.state = state

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        state_node = env[self.state.name]
        if state_node.label in pgraph.plan.accepting:
            return None
        return f"state {state_node.label} is not an accepting state (accepting: {', '.join(pgraph.plan.accepting)})"
    
    def describe(self) -> str:
        return f"IsAccepting({self.state.name})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that state '{self.state.name}' is an accepting state."

class IsTerminating(Spec):
    def __init__(self, state: QState):
        self.state = state

    def check(self, pgraph: ProvGraph, env: Env, proof_cache: dict) -> str | None:
        state_node = env[self.state.name]
        if state_node.label in pgraph.plan.terminating:
            return None
        return f"state {state_node.label} is not a terminating state (terminating: {', '.join(pgraph.plan.terminating)})"
    
    def describe(self) -> str:
        return f"IsTerminating({self.state.name})"

    def raw_formula(self) -> str:
        return self.describe()

    def fix(self) -> str:
        return f"Ensure that state '{self.state.name}' is a terminating state."

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cache_reachability(func) -> Callable[[StateNode, ProvGraph], bool]:
    import weakref
    cache: dict[int, dict[str, bool]] = {}
    _graph_refs: dict[int, weakref.ref] = {}

    def _cleanup(wr, _gid_holder=[]):
        gid = _gid_holder.pop(0)
        cache.pop(gid, None)
        _graph_refs.pop(gid, None)

    def wrapper(s: StateNode, pgraph: ProvGraph) -> bool:
        gid = id(pgraph)
        if gid not in _graph_refs:
            # Register weak reference with cleanup callback
            holder = [gid]
            ref = weakref.ref(pgraph, lambda wr, h=holder: (cache.pop(h[0], None), _graph_refs.pop(h[0], None)))
            _graph_refs[gid] = ref
            cache[gid] = {}
        elif _graph_refs[gid]() is not pgraph:
            # id recycled — different object, clear stale entry
            cache[gid] = {}
            holder = [gid]
            _graph_refs[gid] = weakref.ref(pgraph, lambda wr, h=holder: (cache.pop(h[0], None), _graph_refs.pop(h[0], None)))
        graph_cache = cache[gid]
        key = s.label
        if key not in graph_cache:
            graph_cache[key] = func(s, pgraph)
        return graph_cache[key]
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

def _check_argument(*indices: int | str, ty: tuple[type, ...] = (Quantifier,)):
    """Decorator factory that validates specific arguments match expected types.

    Parameters
    ----------
    *indices : int | str
        Positional indices or keyword names of arguments to validate.
    ty : tuple[type, ...]
        Allowed types for the specified arguments.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for idx in indices:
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


def ForAll(q: _Quantifiers, *, body: Spec, fix: str, desc: str | None = None) -> Spec:
    return _build_quantification(q, body,
                                 func=lambda q, body:
                                    ForallCall(q, body=body, fix=fix, desc=desc)        if isinstance(q, QCall)
                                    else ForAllVar(q, body=body, fix=fix, desc=desc)    if isinstance(q, QVar)
                                    else ForAllState(q, body=body, fix=fix, desc=desc))


def Exists(q: _Quantifiers, *, body: Spec, fix: str, desc: str | None = None) -> Spec:
    return _build_quantification(q, body,
                                 func=lambda q, body:
                                    ExistsCall(q, body=body, fix=fix, desc=desc)        if isinstance(q, QCall)
                                    else ExistsVar(q, body=body, fix=fix, desc=desc)    if isinstance(q, QVar)
                                    else ExistsState(q, body=body, fix=fix, desc=desc))

@_check_argument(0)
def output_of(qcall: QCall) -> OutputOf:
    return OutputOf(qcall)

@_check_argument(0)
def input_of(qcall: QCall, index: int | str) -> InputOf:
    return InputOf(qcall, index)

def call(name: str, action_name: str) -> QCall:
    return QCall(name, action=action_name)

def var(name: str, sort: str | type | z3.SortRef) -> QVar:
    return QVar(name, sort=sort)

def at_state(var_name: str | OutputOf, state_label: str | QState) -> VarAt:
    return VarAt(var_name, state_label)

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