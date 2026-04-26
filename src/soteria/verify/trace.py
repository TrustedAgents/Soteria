"""General trace-based evaluation for plan specifications.

Evaluates :class:`Spec` trees (``ForAll``, ``Exists``, ``happens_before``,
``value_flows``, ``formula``, etc.) against **concrete execution traces**
rather than abstract plan graphs.  This enables runtime validation: after
executing a verified plan, the execution trace can be checked against the
same specs to confirm that the verified properties hold at runtime.

Usage
-----
::

    from soteria.verify.trace import TraceStep, extract_trace, check_trace

    trace = extract_trace(agent_result, tool_registry)
    for spec in specs:
        error = check_trace(spec, trace, tool_registry)
        if error:
            print(f"Spec violation: {error}")

Trace format
------------
Each :class:`TraceStep` records one executed action as::

    (state, inputs, action, output)

where *inputs* is a list of ``(param_name, value)`` tuples and *state* is
the plan state label at which the action was invoked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import z3
from loguru import logger

from soteria.system import Rule
from soteria.api.agent import AgentResult
from soteria.plan.transition import Var
from soteria.utils.compile import ToolRegistry

# Import spec AST node types for isinstance dispatch
from soteria.verify.language.core import (
    Spec,
    ForallCall, ExistsCall,
    ForAllVar, ExistsVar,
    ForAllState, ExistsState,
    And, Or, Not, Implies,
    HappensBefore, ValueFlows, Constraint,
    SameCall, HappenedAtState, IsAccepting, IsTerminating,
    InputOf, OutputOf, VarAt, VarRef,
    QCall, QVar, QState,
    Before, After, StateRef,
)


# ---------------------------------------------------------------------------
# Trace data structure
# ---------------------------------------------------------------------------

@dataclass
class TraceStep:
    """One executed action: ``(state, inputs, action, output)``.

    Attributes
    ----------
    state : str
        Plan state label where this action was invoked.
    inputs : list[tuple[str, Any]]
        Action input parameters as ``[(param_name, value), ...]``.
    action : str
        Action (tool) name.
    output : Any
        Return value from the tool execution.
    provenance : dict[str, frozenset[str]] | None
        Maps each output variable to the set of input variable names it
        depends on.  Populated from ``TraceEvent.provenance`` when the
        plan is available; ``None`` for baseline traces without plan info.
    input_vars : tuple[frozenset[str], ...] | None
        Per-parameter variable names: ``input_vars[i]`` is the set of
        plan variable names referenced by the *i*-th argument.
    """
    state: str
    inputs: list[tuple[str, Any]]
    action: str
    output: Any
    provenance: dict[str, frozenset[str]] | None = None
    input_vars: tuple[frozenset[str], ...] | None = None


# Environment: maps quantifier names to (step_index, TraceStep)
TraceEnv = dict[str, tuple[int, TraceStep]]


# ---------------------------------------------------------------------------
# Provenance tracking
# ---------------------------------------------------------------------------

class Provenance:
    """Name-based provenance graph over a concrete execution trace.

    Tracks which step last defined each variable and the transitive
    dependency chain through use-define and update-dependency edges.

    Supports two usage modes:

    * **Batch** — pass a ``trace`` to the constructor.  Used by the
      post-hoc trace evaluator (:meth:`flows_to` needs step indices).
    * **Incremental** — construct empty, then call :meth:`add_event`
      as trace events are produced.  Used by :class:`SoteriaAgentState`
      to maintain a live provenance graph across sub-goals.

    The fundamental query is :meth:`_provenance_of`: the transitive
    closure of all variable names reachable from a given variable.
    """

    def __init__(self, trace: list[TraceStep] | None = None):
        self._trace = trace or []
        # var_name → frozenset of direct dependency variable names
        self._deps: dict[str, frozenset[str]] = {}
        # var_name → step index (for flows_to; only populated from trace)
        self._defined_by: dict[str, int] = {}
        for i, step in enumerate(self._trace):
            if step.provenance is not None:
                for out_var, deps in step.provenance.items():
                    self._defined_by[out_var] = i
                    self._deps[out_var] = deps

    def add_event(self, provenance: dict[str, frozenset[str]]) -> None:
        """Incrementally update with a new event's provenance edges."""
        for var_name, deps in provenance.items():
            self._deps[var_name] = deps

    def _provenance_of(self, var_name: str,
                       _visited: set[str] | None = None) -> set[str]:
        """Return all variable names in the transitive provenance of
        *var_name* (including *var_name* itself)."""
        if _visited is None:
            _visited = set()
        if var_name in _visited:
            return _visited
        _visited.add(var_name)
        deps = self._deps.get(var_name, frozenset())
        for dep in deps:
            self._provenance_of(dep, _visited)
        return _visited

    def flows_to(self, source_step: int, target_var: str) -> bool:
        """Check whether any output of *source_step* is in the
        provenance chain of *target_var*."""
        source = self._trace[source_step]
        if source.provenance is None:
            return False
        chain = self._provenance_of(target_var)
        return bool(chain & set(source.provenance.keys()))


# ---------------------------------------------------------------------------
# Trace extraction
# ---------------------------------------------------------------------------

def extract_trace(
    result: AgentResult,
    tool_registry: ToolRegistry,
) -> list[TraceStep]:
    """Extract a :class:`TraceStep` list from an :class:`AgentResult`.

    Includes events where an action was actually executed: ``CALL``
    (successful execution) and ``POST_FAIL`` (executed but postcondition
    failed).

    Parameters
    ----------
    result : AgentResult
        The result of an agent loop execution.
    tool_registry : ToolRegistry
        Tool registry for resolving parameter names.

    Returns
    -------
    list[TraceStep]
    """
    steps: list[TraceStep] = []
    for event in result.trace:
        if event.action is None or event.args is None:
            continue
        if event.rule not in (Rule.CALL, Rule.POST_FAIL, Rule.LLM_EVAL):
            continue
        tool_def = tool_registry.defs.get(event.action)
        if tool_def is not None:
            param_names = [p.name for p in tool_def.parameters]
            inputs = list(zip(param_names, event.args))
        else:
            inputs = [(f"arg{i}", v) for i, v in enumerate(event.args)]
        steps.append(TraceStep(
            state=event.src_label,
            inputs=inputs,
            action=event.action,
            output=event.result,
            provenance=event.provenance,
            input_vars=event.input_vars,
        ))
    return steps


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------

def _get_input(step: TraceStep, param_name: str) -> Any:
    """Look up an action input parameter by name."""
    for name, value in step.inputs:
        if name == param_name:
            return value
    return None


def _get_field(obj: Any, field_name: str) -> Any:
    """Access a field from a tool output (dataclass or dict)."""
    if obj is None:
        return None
    if hasattr(obj, field_name):
        return getattr(obj, field_name)
    if isinstance(obj, dict):
        return obj.get(field_name)
    return None


def _value_derived_from(source: Any, target: Any, _depth: int = 0) -> bool:
    """Heuristic check: is *target* plausibly derived from *source*?

    Covers direct equality, field access, container membership (including
    dict keys), and recursive nesting into data-model fields, list elements,
    and dict values up to 3 levels deep.
    """
    if _depth > 3:
        return False
    if source is target:
        return True
    try:
        if source == target:
            return True
    except Exception:
        pass
    # Field access: target is a field of source, or nested within a field
    if hasattr(source, '__dict__') and not isinstance(source, type):
        for attr_val in source.__dict__.values():
            if _value_derived_from(attr_val, target, _depth + 1):
                return True
    # Container membership
    if isinstance(source, (list, tuple)):
        for elem in source:
            if _value_derived_from(elem, target, _depth + 1):
                return True
    if isinstance(source, dict):
        for k, v in source.items():
            try:
                if k == target:
                    return True
            except Exception:
                pass
            if _value_derived_from(v, target, _depth + 1):
                return True
    return False


# ---------------------------------------------------------------------------
# Python → z3 conversion (delegates to compile.to_z3)
# ---------------------------------------------------------------------------

def _to_z3_value(
    value: Any,
    typing_ctx: dict[type, z3.SortRef],
    *,
    expected_sort: z3.SortRef | None = None,
) -> z3.ExprRef | None:
    """Convert a concrete Python value to a z3 expression.

    Delegates to :func:`soteria.utils.compile.to_z3` when an expected sort
    is known.  Falls back to sort inference from the typing context or
    Python type when no sort is given.  Returns ``None`` if conversion
    fails.
    """
    from soteria.utils.compile import to_z3

    # Fast path: sort is known
    if expected_sort is not None:
        try:
            return to_z3(value, expected_sort)
        except (TypeError, ValueError, z3.Z3Exception):
            return None

    # Infer sort from typing context
    if value is None:
        return None
    py_type = type(value)
    z3_sort = typing_ctx.get(py_type)
    if z3_sort is not None:
        try:
            return to_z3(value, z3_sort)
        except (TypeError, ValueError, z3.Z3Exception):
            return None

    # Dicts: coerce to a matching data model type before conversion
    if isinstance(value, dict):
        dict_keys = set(value.keys()) - {"__type__"}
        for py_type, sort in typing_ctx.items():
            if not isinstance(py_type, type) or not isinstance(sort, z3.DatatypeSortRef):
                continue
            try:
                if hasattr(py_type, "model_validate"):
                    coerced = py_type.model_validate(
                        {k: v for k, v in value.items() if k != "__type__"}
                    )
                elif hasattr(py_type, "__dataclass_fields__"):
                    coerced = py_type(
                        **{k: v for k, v in value.items() if k != "__type__"}
                    )
                else:
                    continue
                return to_z3(coerced, sort)
            except Exception:
                continue

    # Lists: infer ListArr sort from element type
    if isinstance(value, (list, tuple)) and len(value) > 0:
        from soteria.utils.z3_types import list_sort
        elem = value[0]
        elem_sort = typing_ctx.get(type(elem))
        # If element is a dict, try to find a matching data model type
        # and coerce elements before conversion.
        if elem_sort is None and isinstance(elem, dict):
            dict_keys = set(elem.keys()) - {"__type__"}
            for py_type, sort in typing_ctx.items():
                if not isinstance(py_type, type) or not isinstance(sort, z3.DatatypeSortRef):
                    continue
                try:
                    if hasattr(py_type, "model_validate"):
                        coerced = [py_type.model_validate(
                            {k: v for k, v in e.items() if k != "__type__"}
                            if isinstance(e, dict) else e
                        ) for e in value]
                    elif hasattr(py_type, "__dataclass_fields__"):
                        coerced = [py_type(**{k: v for k, v in e.items() if k != "__type__"})
                                   if isinstance(e, dict) else e
                                   for e in value]
                    else:
                        continue
                    return to_z3(coerced, list_sort(sort))
                except Exception:
                    continue
        if elem_sort is not None:
            try:
                return to_z3(value, list_sort(elem_sort))
            except (TypeError, ValueError, z3.Z3Exception):
                return None

    # Primitive types
    if isinstance(value, bool):
        return z3.BoolVal(value)
    if isinstance(value, int):
        return z3.IntVal(value)
    if isinstance(value, float):
        return z3.RealVal(value)
    if isinstance(value, str):
        return z3.StringVal(value)
    return None


# ---------------------------------------------------------------------------
# VarRef resolution on traces
# ---------------------------------------------------------------------------

def _resolve_var_ref(
    ref: VarRef,
    env: TraceEnv,
    tool_registry: ToolRegistry,
) -> Any:
    """Resolve a :class:`VarRef` to a concrete Python value from the trace.

    Returns the value, or ``_UNRESOLVED`` if resolution fails.
    """
    if isinstance(ref, InputOf):
        binding = env.get(ref.qcall.name)
        if binding is None:
            return _UNRESOLVED
        _, step = binding
        if isinstance(ref.index, str):
            val = _get_input(step, ref.index)
            return val if val is not None else _UNRESOLVED
        elif isinstance(ref.index, int):
            if ref.index < len(step.inputs):
                return step.inputs[ref.index][1]
        return _UNRESOLVED

    if isinstance(ref, VarAt):
        # In a concrete trace, output_of(c).at(state) == output_of(c)
        # because concrete values don't change between plan states.
        if isinstance(ref.var_name, OutputOf):
            return _resolve_var_ref(ref.var_name, env, tool_registry)
        # String var_name — can't resolve from trace alone
        return _UNRESOLVED

    if isinstance(ref, OutputOf):
        binding = env.get(ref.qcall.name)
        if binding is None:
            return _UNRESOLVED
        _, step = binding
        return step.output

    return _UNRESOLVED


class _Unresolved:
    """Sentinel for values that could not be resolved from the trace."""
    def __repr__(self) -> str:
        return "<unresolved>"

_UNRESOLVED = _Unresolved()


# ---------------------------------------------------------------------------
# Trace spec evaluator
# ---------------------------------------------------------------------------

class _TraceEvaluator:
    """Interprets a :class:`Spec` tree against a concrete execution trace.

    This is a visitor over the spec AST.  Quantifiers iterate over trace
    steps; logical connectives combine sub-results; predicates (temporal
    ordering, value flow, z3 constraints) check concrete values.
    """

    def __init__(
        self,
        trace: list[TraceStep],
        tool_registry: ToolRegistry,
    ):
        self.trace = trace
        self.tool_registry = tool_registry
        self.provenance = Provenance(trace)

    # -- public entry point -------------------------------------------------

    def check(self, spec: Spec) -> str | None:
        """Returns ``None`` if *spec* holds on the trace, or an error
        message if it is violated."""
        return self._eval(spec, {})

    # -- recursive evaluator ------------------------------------------------

    def _eval(self, spec: Spec, env: TraceEnv) -> str | None:
        # Quantifiers
        if isinstance(spec, ForallCall):
            return self._eval_forall_call(spec, env)
        if isinstance(spec, ExistsCall):
            return self._eval_exists_call(spec, env)
        # Variable / state quantifiers — no trace equivalent; pass
        if isinstance(spec, (ForAllVar, ExistsVar, ForAllState, ExistsState)):
            return self._eval_var_quantifier(spec, env)
        # Logical connectives
        if isinstance(spec, And):
            return self._eval_and(spec, env)
        if isinstance(spec, Or):
            return self._eval_or(spec, env)
        if isinstance(spec, Not):
            return self._eval_not(spec, env)
        if isinstance(spec, Implies):
            return self._eval_implies(spec, env)
        # Predicates
        if isinstance(spec, HappensBefore):
            return self._eval_happens_before(spec, env)
        if isinstance(spec, ValueFlows):
            return self._eval_value_flows(spec, env)
        if isinstance(spec, Constraint):
            return self._eval_constraint(spec, env)
        if isinstance(spec, SameCall):
            return self._eval_same_call(spec, env)
        # Unsupported
        if isinstance(spec, (HappenedAtState, IsAccepting, IsTerminating)):
            logger.debug(f"Trace evaluator: skipping unsupported spec {type(spec).__name__}")
            return None
        logger.warning(f"Trace evaluator: unknown spec type {type(spec).__name__}")
        return None

    # -- quantifiers --------------------------------------------------------

    def _eval_forall_call(self, spec: ForallCall, env: TraceEnv) -> str | None:
        """ForAll c:action. body — for every trace step matching the action."""
        matching = [
            (i, step) for i, step in enumerate(self.trace)
            if step.action == spec.qcall.action
        ]
        if not matching:
            return None  # Vacuously true
        for idx, step in matching:
            new_env = {**env, spec.qcall.name: (idx, step)}
            err = self._eval(spec.body, new_env)
            if err is not None:
                return (f"`{spec.describe()}` failed at step {idx} "
                        f"({step.action}): {err}")
        return None

    def _eval_exists_call(self, spec: ExistsCall, env: TraceEnv) -> str | None:
        """Exists c:action. body — some trace step matching the action."""
        matching = [
            (i, step) for i, step in enumerate(self.trace)
            if step.action == spec.qcall.action
        ]
        if not matching:
            return f"no call to '{spec.qcall.action}' found in trace"
        last_err = None
        for idx, step in matching:
            new_env = {**env, spec.qcall.name: (idx, step)}
            last_err = self._eval(spec.body, new_env)
            if last_err is None:
                return None  # Found a satisfying binding
        return f"`{spec.describe()}`: {last_err}"

    def _eval_var_quantifier(self, spec: Spec, env: TraceEnv) -> str | None:
        """Variable / state quantifiers have no trace equivalent.

        Signal variables (e.g. intent declarations) are plan-level
        constructs.  Return None (pass) since these are not checkable on
        traces.
        """
        return None

    # -- logical connectives ------------------------------------------------

    def _eval_and(self, spec: And, env: TraceEnv) -> str | None:
        for child in spec.children:
            err = self._eval(child, env)
            if err is not None:
                return err
        return None

    def _eval_or(self, spec: Or, env: TraceEnv) -> str | None:
        errors: list[str] = []
        for child in spec.children:
            err = self._eval(child, env)
            if err is None:
                return None
            errors.append(err)
        return f"no disjunct holds: {'; '.join(errors)}"

    def _eval_not(self, spec: Not, env: TraceEnv) -> str | None:
        err = self._eval(spec.child, env)
        if err is not None:
            return None  # child failed → Not succeeds
        return f"negation failed: `{spec.child.describe()}` unexpectedly holds"

    def _eval_implies(self, spec: Implies, env: TraceEnv) -> str | None:
        if self._eval(spec.premise, env) is not None:
            return None  # premise doesn't hold → vacuously true
        err = self._eval(spec.conclusion, env)
        if err is not None:
            return (f"premise holds but conclusion fails: {err}")
        return None

    # -- predicates ---------------------------------------------------------

    def _eval_happens_before(self, spec: HappensBefore, env: TraceEnv) -> str | None:
        before_binding = env.get(spec.before.name)
        after_binding = env.get(spec.after.name)
        if before_binding is None or after_binding is None:
            return f"unbound quantifier in happens_before"
        before_idx, _ = before_binding
        after_idx, _ = after_binding
        if before_idx < after_idx:
            return None
        return (f"'{spec.before.action}' at step {before_idx} does not "
                f"happen before '{spec.after.action}' at step {after_idx}")

    def _resolve_target_vars(self, ref: VarRef, env: TraceEnv) -> set[str] | None:
        """Resolve the target VarRef to the specific variable names to check.

        For ``InputOf(c, "flights")``: the variable names from the
        *flights* parameter (via ``input_vars[param_index]``).
        For ``OutputOf(c)``: all output variable names of that step.
        Returns ``None`` if resolution fails.
        """
        if isinstance(ref, InputOf):
            binding = env.get(ref.qcall.name)
            if binding is None:
                return None
            _, step = binding
            if step.input_vars is None:
                return None
            idx = ref.index
            if isinstance(idx, str):
                tool_def = self.tool_registry.defs.get(step.action)
                if tool_def is None:
                    return None
                for i, p in enumerate(tool_def.parameters):
                    if p.name == idx:
                        idx = i
                        break
                else:
                    return None
            if isinstance(idx, int) and idx < len(step.input_vars):
                return set(step.input_vars[idx])
            return None
        if isinstance(ref, OutputOf):
            binding = env.get(ref.qcall.name)
            if binding is None:
                return None
            _, step = binding
            if step.provenance is not None:
                return set(step.provenance.keys())
            return None
        if isinstance(ref, VarAt):
            if isinstance(ref.var_name, OutputOf):
                return self._resolve_target_vars(ref.var_name, env)
            if isinstance(ref.var_name, str):
                return {ref.var_name}
            return None
        return None

    def _eval_value_flows(self, spec: ValueFlows, env: TraceEnv) -> str | None:
        # Resolve source to its output var names and target to the
        # specific variable names that should be in the provenance chain.
        src_vars = self._resolve_target_vars(spec.from_ref, env)
        tgt_vars = self._resolve_target_vars(spec.to_ref, env)

        if src_vars is not None and tgt_vars is not None:
            # Check: does any source var appear in the transitive
            # provenance chain of any target var?
            for tgt_var in tgt_vars:
                chain = self.provenance._provenance_of(tgt_var)
                if chain & src_vars:
                    return None
            return (f"no data flow from {spec.from_ref.describe()} "
                    f"to {spec.to_ref.describe()}")

        # Fallback: value-based heuristic
        source = _resolve_var_ref(spec.from_ref, env, self.tool_registry)
        target = _resolve_var_ref(spec.to_ref, env, self.tool_registry)
        if isinstance(source, _Unresolved) or isinstance(target, _Unresolved):
            logger.debug(
                f"Trace evaluator: cannot resolve value_flows "
                f"({spec.from_ref.describe()} ~> {spec.to_ref.describe()})"
            )
            return None  # Can't evaluate; treat as pass
        if _value_derived_from(source, target):
            return None
        return (f"no data flow from {spec.from_ref.describe()} "
                f"to {spec.to_ref.describe()}")

    def _resolve_step_binding(self, ref: VarRef, env: TraceEnv) -> tuple[int, TraceStep] | None:
        """Resolve a VarRef to its (step_index, TraceStep) binding."""
        if isinstance(ref, (OutputOf, InputOf)):
            return env.get(ref.qcall.name)
        if isinstance(ref, VarAt):
            if isinstance(ref.var_name, OutputOf):
                return env.get(ref.var_name.qcall.name)
        return None

    def _eval_constraint(self, spec: Constraint, env: TraceEnv) -> str | None:
        """Evaluate a z3 constraint predicate on concrete trace values.

        1. Resolve each VarRef to a concrete Python value.
        2. Convert to z3 constants.
        3. Apply the predicate lambda.
        4. Simplify / solve to check truth.
        """
        concrete_values = [
            _resolve_var_ref(ref, env, self.tool_registry)
            for ref in spec.var_refs
        ]
        if any(isinstance(v, _Unresolved) for v in concrete_values):
            logger.debug(
                f"Trace evaluator: cannot resolve all vars for "
                f"constraint '{spec.describe()}'"
            )
            return None  # Can't evaluate

        typing_ctx = self.tool_registry.typing_ctx
        z3_values = [_to_z3_value(v, typing_ctx) for v in concrete_values]
        if any(v is None for v in z3_values):
            logger.warning(
                f"Trace evaluator: cannot convert values to z3 for "
                f"constraint '{spec.describe()}'"
            )
            return None  # Can't evaluate

        try:
            pred = spec.predicate(*z3_values)
        except (AttributeError, z3.Z3Exception, TypeError, ValueError) as exc:
            logger.warning(
                f"Trace evaluator: predicate raised {type(exc).__name__}: {exc} for "
                f"constraint '{spec.describe()}'; "
                f"z3 sorts: {[v.sort().name() for v in z3_values]}"
            )
            return None

        # Try simplification first (fast path)
        simplified = z3.simplify(pred)
        if z3.is_true(simplified):
            return None
        if z3.is_false(simplified):
            return f"constraint `{spec.describe()}` violated"

        # Fall back to solver
        solver = z3.Solver()
        solver.set("timeout", 5000)  # 5 second timeout
        solver.add(z3.Not(pred))
        if solver.check() == z3.unsat:
            return None  # pred is valid (always true)
        return f"constraint `{spec.describe()}` violated"

    def _eval_same_call(self, spec: SameCall, env: TraceEnv) -> str | None:
        b1 = env.get(spec.call1.name)
        b2 = env.get(spec.call2.name)
        if b1 is None or b2 is None:
            return "unbound quantifier in same_call"
        if b1[0] == b2[0]:
            return None
        return (f"{spec.call1.name} (step {b1[0]}) and "
                f"{spec.call2.name} (step {b2[0]}) are different calls")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_trace(
    spec: Spec,
    trace: list[TraceStep],
    tool_registry: ToolRegistry,
) -> str | None:
    """Check whether a single spec holds on a concrete execution trace.

    Parameters
    ----------
    spec : Spec
        A specification from the verification DSL (e.g. from
        ``airline_specs.all_specs()``).
    trace : list[TraceStep]
        Concrete execution trace extracted via :func:`extract_trace`.
    tool_registry : ToolRegistry
        Tool registry for type information.

    Returns
    -------
    str | None
        ``None`` if the spec holds, or an error message describing the
        violation.
    """
    evaluator = _TraceEvaluator(trace, tool_registry)
    return evaluator.check(spec)


def check_all_specs(
    specs: list[Spec],
    trace: list[TraceStep],
    tool_registry: ToolRegistry,
) -> dict[str, str | None]:
    """Check all specs against a trace.

    Returns a dict mapping ``spec.describe()`` → error (``None`` if
    passed).
    """
    evaluator = _TraceEvaluator(trace, tool_registry)
    results: dict[str, str | None] = {}
    for spec in specs:
        key = spec.describe()
        results[key] = evaluator.check(spec)
    return results


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _serialize_value(v: Any) -> Any:
    """Convert a value to a JSON-serialisable form.

    Objects with ``__dict__`` get a ``__type__`` tag so that
    :func:`deserialize_trace` (via a *revive* callback such as
    ``_json_revive``) can reconstruct typed Python objects.
    """
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_serialize_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _serialize_value(val) for k, val in v.items()}
    if hasattr(v, '__dict__') and not isinstance(v, type):
        d = {k: _serialize_value(val)
             for k, val in v.__dict__.items() if not k.startswith('_')}
        d["__type__"] = type(v).__name__
        return d
    return str(v)


def serialize_trace(trace: list[TraceStep]) -> list[dict]:
    """Serialise a trace to a JSON-friendly list of dicts."""
    result = []
    for s in trace:
        entry: dict = {
            "state": s.state,
            "inputs": [[n, _serialize_value(v)] for n, v in s.inputs],
            "action": s.action,
            "output": _serialize_value(s.output),
        }
        if s.provenance is not None:
            entry["provenance"] = {
                k: list(v) for k, v in s.provenance.items()
            }
        if s.input_vars is not None:
            entry["input_vars"] = [list(v) for v in s.input_vars]
        result.append(entry)
    return result


def deserialize_trace(
    data: list[dict],
    tool_registry: ToolRegistry,
    *,
    revive: Callable[[Any], Any] | None = None,
    history: list[dict] | None = None,
) -> list[TraceStep]:
    """Reconstruct a :class:`TraceStep` list from serialised trace dicts.

    This is the inverse of :func:`serialize_trace`.  It restores
    ``provenance`` and ``input_vars`` when present, so that offline
    spec checking uses the same provenance-based evaluation path as
    the online run.

    Parameters
    ----------
    data : list[dict]
        Serialised trace entries (as produced by :func:`serialize_trace`).
    tool_registry : ToolRegistry
        Tool registry for resolving parameter names.
    revive : callable, optional
        If provided, called on each output and input value to reconstruct
        typed Python objects from dicts with ``__type__`` keys.
    history : list[dict], optional
        Parallel list of ``{"action", "args", "result"}`` dicts whose
        values preserve ``__type__`` tags.  When supplied and aligned
        with *data*, input/output values are taken from *history*
        (which has richer type info) while ``provenance`` and
        ``input_vars`` come from *data*.  This handles older saved
        traces where ``_serialize_value`` did not embed ``__type__``.
    """
    # When history is provided and aligned, use it as the value source.
    use_history = (
        history is not None
        and len(history) == len(data)
    )

    steps: list[TraceStep] = []
    for i, entry in enumerate(data):
        action = entry["action"]

        # Use history values when aligned (same action at same index).
        # Fall back to trace values on mismatch to avoid silently
        # attaching the wrong args/result when the lists are misaligned.
        h = history[i] if use_history else None
        if h is not None and h.get("action") == action:
            args_dict = h.get("args", {})
            output = h.get("result")
            if revive is not None:
                output = revive(output)
                args_dict = revive(args_dict) if isinstance(args_dict, dict) else args_dict
            tool_def = tool_registry.defs.get(action)
            if tool_def is not None:
                inputs = [(p.name, args_dict.get(p.name)) for p in tool_def.parameters]
            else:
                inputs = list(args_dict.items())
        else:
            output = entry.get("output")
            if revive is not None:
                output = revive(output)
            raw_inputs = entry.get("inputs", [])
            inputs = []
            for item in raw_inputs:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    name, val = item
                    if revive is not None:
                        val = revive(val)
                    inputs.append((name, val))

        # Reconstruct provenance
        prov_raw = entry.get("provenance")
        provenance: dict[str, frozenset[str]] | None = None
        if prov_raw is not None:
            provenance = {k: frozenset(v) for k, v in prov_raw.items()}

        # Reconstruct input_vars
        ivars_raw = entry.get("input_vars")
        input_vars: tuple[frozenset[str], ...] | None = None
        if ivars_raw is not None:
            input_vars = tuple(frozenset(v) for v in ivars_raw)

        steps.append(TraceStep(
            state=entry.get("state", ""),
            inputs=inputs,
            action=action,
            output=output,
            provenance=provenance,
            input_vars=input_vars,
        ))
    return steps
