"""Tool and plan registries.

Contains:
- ToolRegistry: Maps action names to callables, manages typing context
- PlanRegistry: Registers verified sub-plans, derives contracts
- type_str_to_sort: DSL type string → Z3 sort conversion
- tool_def_from_callable: Creates ToolDef from Python callables
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, List, Dict, Literal, Optional, Tuple, Union, get_args, get_origin, get_type_hints
from types import UnionType

from loguru import logger
import z3

from soteria.utils.z3_types import (
    list_sort, dict_sort, array_sort,
)
from soteria.utils.z3_eval import type_to_str, to_z3, from_z3
from soteria.utils.data_model_transformer import _type_to_sort, to_z3_datatype, _extract_fields, _is_data_model
from soteria.utils.schemas import ContractDef, ParamDef, ToolDef
from soteria.plan.transition import ActionContract, Val, Var

def _deep_copy_result(value: Any) -> Any:
    """Deep-copy a tool result to sever ties with mutable database objects.

    Uses Pydantic's ``model_copy(deep=True)`` for models and
    ``copy.deepcopy`` as a fallback.  Primitives are returned as-is.
    """
    if value is None or isinstance(value, (int, float, str, bool)):
        return value
    if isinstance(value, list):
        return [_deep_copy_result(v) for v in value]
    if isinstance(value, tuple):
        copied = [_deep_copy_result(v) for v in value]
        # namedtuples expose _make; plain tuples do not
        if hasattr(value, '_make'):
            return value._make(copied)
        return tuple(copied)
    if isinstance(value, dict):
        return {k: _deep_copy_result(v) for k, v in value.items()}
    if hasattr(value, 'model_copy'):
        return value.model_copy(deep=True)
    import copy
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


_BUILTIN_TYPES_MAP = {
    "int": z3.IntSort(),
    "bool": z3.BoolSort(),
    "real": z3.RealSort(),
    "float": z3.RealSort(),
    "string": z3.StringSort(),
    "str": z3.StringSort(),
    "list[int]": array_sort(z3.IntSort()),
    "list[bool]": array_sort(z3.BoolSort()),
    "list[float]": array_sort(z3.RealSort()),
    "list[str]": array_sort(z3.StringSort()),
}

_BUILTIN_PYTYPE_MAP = {
    "int": int,
    "bool": bool,
    "real": float,
    "float": float,
    "string": str,
    "str": str,
    "list[int]": List[int],
    "list[bool]": List[bool],
    "list[float]": List[float],
    "list[str]": List[str],
}


def _parse_type_str(type_str: str) -> type:
    """Parse a DSL type string into a Python type.

    Used for auto-generating contracts from ToolDef parameters.
    Falls back to ``str`` for unknown types.
    """
    return _BUILTIN_PYTYPE_MAP.get(type_str.lower(), str)

def type_str_to_sort(
    type_str: str | type,
    custom_sorts: dict[str, z3.SortRef] | None = None,
) -> z3.SortRef:
    """Convert a human-readable type string to a z3 SortRef.

    Parameters
    ----------
    type_str : str | type
        One of the built-in type strings (``"int"``, ``"string"``,
        ``"array_int"``, ``"dict_real"``, …) or a name registered in
        *custom_sorts*.
    custom_sorts : dict[str, z3.SortRef] | None
        Optional mapping of custom type names to pre-built Z3 sorts (e.g.
        DatatypeSortRef instances created via ``to_z3_datatype``).  Looked up
        *after* the built-in types, with an exact case-sensitive match on the
        original *type_str* (before lowercasing).
    """
    # Custom sorts take priority over built-ins for exact-name matches
    if custom_sorts and type_str in custom_sorts:
        return custom_sorts[type_str]

    t = type_str.lower().strip()
    if t in _BUILTIN_TYPES_MAP:
        return _BUILTIN_TYPES_MAP[t]

    # Recognize compound types: list[X] and dict[K, V] where X/K/V may
    # be custom sorts (e.g. list[Order], dict[str, Order]).
    import re
    list_match = re.fullmatch(r'list\[(.+)\]', type_str.strip())
    if list_match:
        inner = list_match.group(1).strip()
        try:
            inner_sort = type_str_to_sort(inner, custom_sorts)
            return array_sort(inner_sort)
        except ValueError:
            pass  # fall through to error below

    dict_match = re.fullmatch(r'dict\[(.+),\s*(.+)\]', type_str.strip())
    if dict_match:
        key_str, val_str = dict_match.group(1).strip(), dict_match.group(2).strip()
        try:
            key_sort = type_str_to_sort(key_str, custom_sorts)
            val_sort = type_str_to_sort(val_str, custom_sorts)
            return dict_sort(key_sort, val_sort)
        except ValueError:
            pass  # fall through to error below

    available = list(_BUILTIN_TYPES_MAP.keys())
    if custom_sorts:
        available += [k for k in custom_sorts if k not in _BUILTIN_TYPES_MAP]
    raise ValueError(
        f"Unknown type: {type_str!r}.\n"
        f"Fix: use one of the available types: {available}. "
        f"You can also use list[T] or dict[K, V] where T/K/V is any known type "
        f"(e.g. list[Order], dict[str, Order])."
    )


class ToolRegistry:
    """
    Maps action names to Python callables and provides eval_action.

      eval_action(f, args) → (result, None)      on success
                           → (None, error_str)   on failure
    """

    def __init__(self, tools: dict[str, Callable[..., Val]] | None = None, typing_ctx: dict[type, z3.SortRef] | None = None) -> None:
        self.tools: dict[str, Callable[..., Val]] = tools or {}
        self.typing_ctx: dict[type, z3.SortRef] = typing_ctx or {}
        self.defs: dict[str, ToolDef] = {}

        def noop() -> int:
            """A no-op tool that returns 0."""
            return 0
        noop_tool = tool_def_from_callable(noop, self, description="A no-op tool that always returns 0.")
        self.tools["noop"] = noop_tool.callable
        self.defs["noop"] = noop_tool

    def register(self, tool_def: ToolDef) -> None:
        # Auto-generate a contract_def if one isn't provided.
        # This ensures the tool can be used in plan compilation.
        if tool_def.contract_def is None:
            param_list = [
                ParamDef(name=p.name, type=p.type, description=p.description)
                for p in tool_def.parameters
            ]
            tool_def = ToolDef(
                name=tool_def.name,
                description=tool_def.description,
                parameters=tool_def.parameters,
                callable=tool_def.callable,
                contract_def=ContractDef(
                    params=param_list,
                    result_type="str",  # Default return type
                    pre="true",
                    post="true",
                ),
                intervention=tool_def.intervention,
                contract_source=tool_def.contract_source or "auto-generated",
                mutates_state=tool_def.mutates_state,
            )
        self.tools[tool_def.name] = tool_def.callable
        self.defs[tool_def.name] = tool_def
        self._invalidate_openai_cache()

    def get_description(self, tool_name: str) -> str:
        tool_def = self.defs.get(tool_name)
        if tool_def is None:
            raise ValueError(f"Tool '{tool_name}' is not registered")
        return tool_def.description

    def update_typing_ctx(self, new_ctx: dict[type, z3.SortRef]) -> None:
        self.typing_ctx.update(new_ctx)        
    
    @property
    def nominal_ctx(self) -> dict[str, z3.SortRef]:
        """Return a mapping of type-name strings to Z3 sorts for the current typing context."""
        return {type_to_str(ty): sort for ty, sort in self.typing_ctx.items()} | _BUILTIN_TYPES_MAP

    @property
    def nominal_pyty_ctx(self) -> dict[str, type]:
        result = {type_to_str(ty): ty for ty in self.typing_ctx.keys()}
        # Also key by Z3 sort name so from_z3 can resolve Union/Optional sorts
        # by their Z3 name (e.g. "Union3_Foo_Bar_Baz") in addition to the DSL
        # type string (e.g. "Foo | Bar | Baz").
        for ty, sort in self.typing_ctx.items():
            if isinstance(sort, z3.SortRef):
                result.setdefault(sort.name(), ty)
        return result | _BUILTIN_PYTYPE_MAP

    @property
    def tool_defs(self) -> List[ToolDef]:
        return list(self.defs.values())

    @property
    def write_actions(self) -> set[str]:
        """Return the set of tool names that mutate external state (WRITE tools)."""
        return {name for name, td in self.defs.items() if td.mutates_state}
    
    # -- OpenAI function-calling schemas (cached) -------------------------

    def _build_openai_schema(self, tool_def: ToolDef) -> dict[str, Any]:
        """Build an OpenAI function-calling schema from a ``ToolDef``.

        Builds a Pydantic model directly from the callable's
        ``inspect.signature`` (preserving annotations and defaults),
        then calls ``model_json_schema()`` — same approach as tau2-bench.

        As a side effect, any unseen Python types encountered in the
        callable's annotations are compiled to Z3 sorts and registered
        in both ``typing_ctx`` and ``nominal_pyty_ctx``.  Bare
        ``list`` / ``dict`` without type arguments are rejected.
        """
        from pydantic import create_model
        from soteria.utils.data_model_transformer import _type_to_sort

        fn = tool_def.callable
        if fn is None:
            raise ValueError(f"Tool '{tool_def.name}' has no callable")

        sig = inspect.signature(fn)
        try:
            hints = get_type_hints(fn)
        except Exception:
            hints = {}

        fields: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname in ("self", "cls"):
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            anno = hints.get(pname, param.annotation)
            if anno is param.empty:
                anno = Any
            default = param.default
            if default is param.empty:
                default = ...
            self._ensure_type_registered(anno, _type_to_sort)
            fields[pname] = (anno, default)

        # Also register the return type
        ret = hints.get("return")
        if ret is not None and ret is not type(None):
            self._ensure_type_registered(ret, _type_to_sort)

        params_model = create_model(f"{tool_def.name}_params", **fields)
        return {
            "type": "function",
            "function": {
                "name": tool_def.name,
                "description": tool_def.description or "",
                "parameters": params_model.model_json_schema(),
            },
        }

    def _ensure_type_registered(self, py_type: Any, _type_to_sort: Any) -> None:
        """Register *py_type* in both Z3 and Python type contexts if unseen.

        Skips primitives and ``Any``.  For compound types like
        ``list[FlightInfo]``, recursively discovers and registers all
        nested types.  Bare ``list`` / ``dict`` (no type args) are
        rejected by ``_type_to_sort``.
        """
        if py_type is None or py_type is Any:
            return
        if py_type in (str, int, float, bool):
            return
        if py_type in self.typing_ctx:
            return

        type_map: dict[type, z3.SortRef] = dict(self.typing_ctx)
        try:
            _type_to_sort(py_type, type_map)
        except (TypeError, ValueError):
            return

        new_entries = {
            cls: sort for cls, sort in type_map.items()
            if cls not in self.typing_ctx and isinstance(sort, z3.SortRef)
        }
        if new_entries:
            self.update_typing_ctx(new_entries)

    @property
    def openai_schemas(self) -> dict[str, dict[str, Any]]:
        """Precomputed OpenAI function-calling schemas, keyed by tool name.

        Computed lazily on first access and cached.  Invalidated when
        ``register()`` is called.  The Orchestrator/Guardrails read
        this instead of recomputing schemas per executor step.
        """
        if not hasattr(self, "_openai_schemas_cache") or self._openai_schemas_cache is None:
            self._openai_schemas_cache: dict[str, dict[str, Any]] = {}
            for name, td in self.defs.items():
                try:
                    self._openai_schemas_cache[name] = self._build_openai_schema(td)
                except Exception:
                    logger.warning(f"Failed to build OpenAI schema for tool '{name}'")
        return self._openai_schemas_cache

    def get_openai_schemas(self, tool_names: list[str] | None = None) -> list[dict[str, Any]]:
        """Get OpenAI schemas for a subset of tools (or all if *None*).

        Used by guardrails to filter available tools per executor step.
        """
        schemas = self.openai_schemas
        if tool_names is None:
            return list(schemas.values())
        return [schemas[n] for n in tool_names if n in schemas]

    def _invalidate_openai_cache(self) -> None:
        self._openai_schemas_cache = None

    def update_contract(self, tool: str | Callable, contract: ContractDef):
        """Update the contract for a registered tool."""
        if isinstance(tool, str):
            tool_name = tool
        else:
            # Look up the tool name by callable
            matches = [name for name, fn in self.tools.items() if fn == tool]
            if not matches:
                raise ValueError(f"Tool {tool} is not registered")
            elif len(matches) > 1:
                raise ValueError(f"Multiple tools match {tool}: {matches}")
            tool_name = matches[0]

        if tool_name not in self.defs:
            raise ValueError(f"Tool {tool_name} is not registered")

        self.defs[tool_name].contract_def = contract

    def eval_action(
        self,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[Val, None] | tuple[None, str]:
        logger.info(f"Evaluating action {action} with arguments {args}")
        fn = self.tools.get(action)
        if fn is None:
            return None, f"Unknown action: {action!r}"
        try:
            result = fn(*args)
            # Deep-copy the result so that later database mutations do
            # not corrupt values stored in plan state (sigma) or trace
            # events.  Tool functions (e.g. tau2 get_user_details) may
            # return direct references to mutable database objects.
            result = _deep_copy_result(result)
            return result, None
        except Exception as exc:  # noqa: BLE001
            return None, str(exc)
        

    def make_contract(
        self,
        fn: Callable | None = None,
        params: list[ParamDef] | None = None,
        result_type: str | type | None = None,
        param_types: dict[str, type] | None = None,
        pre: str | None = None,
        post: str | None = None,
    ) -> ContractDef:
        """Build a ContractDef, inferring params and result_type from *fn* when not provided.

        Parameters
        ----------
        fn : callable | None
            Optional callable to infer param names/types and return type from.
            Inference is skipped for any argument already supplied explicitly.
        params : list[ParamDef] | None
            Explicit parameter definitions; overrides inference entirely when provided.
        result_type : str | type | None
            Explicit return type; overrides inference when provided.
        param_types : dict[str, type] | None
            Per-parameter Python-type overrides applied during inference
            (e.g. ``{"amount": float}``).  Ignored when *params* is explicit.
        pre, post : str | None
            Precondition / postcondition DSL strings.  Default to ``"true"``.
        """
        overrides = param_types or {}
        if fn is not None and (params is None or result_type is None):
            try:
                hints = get_type_hints(fn)
            except Exception:
                hints = {}

            sig = inspect.signature(fn)
            type_map: dict[type, z3.SortRef] = {}

            if params is None:
                params = []
                # Check if function has only *args/**kwargs (wrapper functions)
                sig_param_names = [
                    pname for pname, p in sig.parameters.items()
                    if pname not in ("self", "cls")
                    and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                ]

                if not sig_param_names and overrides:
                    # Function has only *args/**kwargs but explicit param_types provided
                    # Build params from overrides instead of signature
                    for pname, ptype in overrides.items():
                        type_map[ptype] = _type_to_sort(ptype, type_map)
                        params.append(ParamDef(name=pname, type=ptype))
                else:
                    # Normal case: iterate over signature parameters
                    for pname, _param in sig.parameters.items():
                        if pname in ("self", "cls"):
                            continue
                        if _param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                            continue  # Skip *args, **kwargs
                        if pname in overrides:
                            type_map[overrides[pname]] = _type_to_sort(overrides[pname], type_map)
                            ptype = overrides[pname]
                        elif pname in hints:
                            type_map[hints[pname]] = _type_to_sort(hints[pname], type_map)
                            ptype = hints[pname]
                        else:
                            ptype = Any
                        params.append(ParamDef(name=pname, type=ptype))

            if result_type is None:
                if "return" in hints:
                    type_map[hints["return"]] = _type_to_sort(hints["return"], type_map)
                    result_type = hints["return"]
                else:
                    result_type = Any

            custom_sorts = {cls: sort for cls, sort in type_map.items() if isinstance(sort, z3.SortRef)}
            self.update_typing_ctx(custom_sorts)

        contract_params = [ParamDef(name=p.name, type=p.type) for p in (params or [])]
        return ContractDef(
            params=contract_params,
            result_type=result_type,
            pre=pre if pre is not None else "true",
            post=post if post is not None else "true",
        )



# ---------------------------------------------------------------------------
# Type-based contract inference
# ---------------------------------------------------------------------------

def _infer_precondition(params: list[ParamDef]) -> str | None:
    """Infer a basic precondition from parameter types.

    Only generates constraints that are *sound* — i.e., they hold for every
    value of the annotated Python type.  Standard Python types (``str``,
    ``int``, ``list``, etc.) don't imply non-empty or bounded values, so
    no constraints are generated for them.

    This is a hook for future ``typing.Annotated``-based constraints
    (e.g., ``Annotated[str, NonEmpty]``).

    Returns a DSL expression string or None if no constraints can be inferred.
    """
    # Currently no standard Python types yield sound, non-tautological
    # preconditions.  When Annotated[] support is added, inspect param
    # metadata here and append clauses.
    return None


# ---------------------------------------------------------------------------
# tool_def_from_callable
# ---------------------------------------------------------------------------

def tool_def_from_callable(
    fn: Callable[..., Val],
    tool_registry: ToolRegistry,
    *,
    name: str | None = None,
    description: str | None = None,
    param_types: dict[str, type] | None = None,
    result_type: type | None = None,
    pre: str | None = None,
    post: str | None = None,
    intervention: str = "auto",
    mutates_state: bool = False,
) -> ToolDef:
    """Build a :class:`ToolDef` from a Python callable.

    Type information is inferred from the callable's signature and type
    annotations.  Explicit overrides (via *param_types*, *result_type*)
    take precedence.  Data-model types (Pydantic ``BaseModel``,
    ``dataclass``) are automatically converted to Z3 datatypes via
    :func:`~soteria.api.data_model_transformer.to_z3_datatype`; nested
    data models are handled recursively.

    Parameters
    ----------
    fn : callable
        The tool implementation.
    name : str | None
        Tool name.  Defaults to ``fn.__name__``.
    description : str | None
        Tool description.  Defaults to the first line of the docstring,
        or the tool name if no docstring is available.
    param_types : dict[str, type] | None
        Explicit types keyed by parameter name, overriding
        annotation-based inference (e.g. ``{"amount": int}``).
    result_type : type | None
        Explicit type for the return value.  Inferred from the
        return annotation when not provided; defaults to ``int``.
    pre : str | None
        Precondition DSL expression string (e.g. ``"amount > 0"``).
    post : str | None
        Postcondition DSL expression string
        (e.g. ``"$__result__ >= 0"``).
    intervention : str
        Intervention policy: ``"auto"``, ``"human"``, or ``"judge"``.

    Returns
    -------
    tuple[ToolDef, dict[str, z3.SortRef], dict[type, z3.SortRef]]
        The constructed tool definition and mappings of discovered custom
        datatype names and types to their Z3 sorts (empty when no data-model types
        are found in the signature).

    Examples
    --------
    >>> def withdraw(account: str, amount: int) -> int: ...
    >>> td, sorts = tool_def_from_callable(withdraw, pre="amount > 0",
    ...                                   post="$__result__ >= 0")

    >>> from dataclasses import dataclass
    >>> @dataclass
    ... class GiftCard:
    ...     source: str
    ...     amount: float
    >>> def redeem(card: GiftCard) -> float: ...
    >>> td, sorts = tool_def_from_callable(redeem)
    >>> assert "GiftCard" in sorts
    """
    tool_name = name or fn.__name__

    # Description: full docstring excluding Raises section, or tool name.
    if description is None:
        doc = inspect.getdoc(fn)
        if doc:
            lines = []
            for line in doc.split("\n"):
                if line.strip().rstrip(":") in ("Raises",):
                    break
                lines.append(line)
            description = "\n".join(lines).strip() or doc.split("\n", 1)[0].strip()
        else:
            description = tool_name

    if pre or post:
        contract_source = "explicit"
    else:
        contract_source = "placeholder"

    # Build the contract (calls make_contract once).
    contract_def = tool_registry.make_contract(
        fn, param_types=param_types, result_type=result_type, pre=pre, post=post
    )

    # Type-based inference: generate basic preconditions from annotations
    # only when *neither* pre nor post was explicitly provided.
    if pre is None and post is None:
        inferred_pre = _infer_precondition(contract_def.params)
        if inferred_pre is not None:
            contract_def.pre = inferred_pre
            contract_source = "type-inferred"

    tool_def = ToolDef(
        name=tool_name,
        description=description,
        parameters=contract_def.params,
        callable=fn,
        contract_def=contract_def,
        intervention=intervention,
        contract_source=contract_source,
        mutates_state=mutates_state,
    )

    tool_registry.register(tool_def)
    return tool_def



# ---------------------------------------------------------------------------
# Plan registry  (hierarchical plans)
# ---------------------------------------------------------------------------

class PlanRegistry:
    """Registry of named, verified sub-plans for hierarchical composition.

    Each registered sub-plan has a derived :class:`ActionContract` that
    summarises its input-output behaviour.  Parent plans reference
    sub-plans by name; the compiler uses the derived contract exactly
    as if it were a tool contract.
    """

    def __init__(self) -> None:
        self._plans: dict[str, 'Plan'] = {}
        self._contracts: dict[str, ActionContract] = {}
        self._result_sorts: dict[str, z3.SortRef] = {}
        self._docstrings: dict[str, str] = {}
        self._dsl_sources: dict[str, str] = {}
        self._pre_defined = set()

    # -- registration -------------------------------------------------------

    def register(self, name: str, plan: 'Plan', docstring: str = "", pre_defined: bool = False, dsl_source: str = "") -> ActionContract:
        """Register a verified sub-plan and derive its contract.

        The *plan* **must** have ``output_vars`` populated (from the
        ``outputs`` block in the DSL).  Raises :class:`ValueError` on
        cycles or missing outputs.
        """
        if name in self._plans:
            raise ValueError(
                f"Sub-plan '{name}' is already registered. "
                f"Use update() to replace an existing registration."
            )
        if not plan.output_vars:
            raise ValueError(
                f"Sub-plan '{name}' has no declared outputs. "
                f"Add an 'outputs {{ ... }}' block to the plan."
            )
        # Cycle detection: sub-plan must not reference *this* plan
        if plan.plan_registry is not None:
            for t in plan.transitions:
                if t.is_sub_plan and t.sub_plan_name == name:
                    raise ValueError(
                        f"Cycle detected: sub-plan '{name}' references itself"
                    )
        plan.analyze()
        contract, result_sort = derive_plan_contract(plan, name)
        self._plans[name] = plan
        self._contracts[name] = contract
        self._result_sorts[name] = result_sort
        self._docstrings[name] = docstring
        self._dsl_sources[name] = dsl_source
        if pre_defined:
            self._pre_defined.add(name)
        return contract

    def plans(self) -> list[str]:
        """Return a list of registered plan names."""
        return list(self._plans.keys())

    def get_plan(self, name: str) -> 'Plan':
        return self._plans[name]

    def get_contract(self, name: str) -> ActionContract:
        return self._contracts[name]

    def get_result_sort(self, name: str) -> z3.SortRef:
        return self._result_sorts[name]
    
    def get_docstring(self, name: str) -> str:
        return self._docstrings[name]

    def get_dsl_source(self, name: str) -> str:
        return self._dsl_sources.get(name, "")

    def has(self, name: str) -> bool:
        return name in self._plans

    def has_halting(self, name: str) -> bool:
        return len(self._plans[name].halting) > 0
    
    def set_docstring(self, name: str, docstring: str) -> None:
        if name not in self._plans:
            raise ValueError(f"Plan '{name}' is not registered")
        self._docstrings[name] = docstring
    
    def update(self, name: str, plan: 'Plan', docstring: str | None = None) -> ActionContract:
        """Replace an existing registration with a recompiled plan.

        Unlike :meth:`register`, this does not raise if *name* is already
        present.  Useful during iterative development when a plan is
        recompiled and needs to be refreshed in the registry.

        Raises :class:`ValueError` if *name* has never been registered.
        """
        if name not in self._plans:
            raise ValueError(
                f"Sub-plan '{name}' is not registered. "
                f"Use register() to add a new plan."
            )
        # Remove the old entry so register() can proceed without collision.
        existing_docstring = self._docstrings.get(name, "")
        existing_dsl = self._dsl_sources.get(name, "")
        del self._plans[name]
        del self._contracts[name]
        del self._result_sorts[name]
        del self._docstrings[name]
        del self._dsl_sources[name]
        pre_defined = name in self._pre_defined
        return self.register(name, plan, docstring=docstring if docstring is not None else existing_docstring, pre_defined=pre_defined, dsl_source=existing_dsl)

    def reset(self) -> None:
        dels = set(self._plans.keys()) - self._pre_defined
        for k in dels:
            del self._plans[k]
            del self._contracts[k]
            del self._result_sorts[k]
            del self._docstrings[k]
            self._dsl_sources.pop(k, None)


def derive_plan_contract(
    plan: 'Plan',
    plan_name: str,
) -> tuple[ActionContract, z3.SortRef]:
    """Derive an :class:`ActionContract` from a verified sub-plan.

    Uses ``plan.output_vars`` (from the ``outputs`` block) to determine
    outputs.  When the sub-plan has halting states the result sort is a
    tagged union ``Accepted(outputs…) | Halted``; otherwise a plain sort
    (single output) or tuple datatype (multiple outputs).

    Returns ``(contract, result_sort)``.
    """
    # --- params: one z3 constant per input variable ---------------------------
    params: list[z3.ExprRef] = []
    input_names: list[str] = list(plan.input_names) if plan.input_names else list(plan.concrete_initial_ctx.keys())
    for vname in input_names:
        sort = plan.typing_ctx[plan.initial_label][vname]
        params.append(z3.Const(f"_p_{vname}", sort))

    # --- result sort ----------------------------------------------------------
    has_halting = len(plan.halting) > 0
    output_vars = plan.output_vars  # dict[str, z3.SortRef]

    if has_halting:
        result_dt = z3.Datatype(f"PResult_{plan_name}")
        result_dt.declare("accepted", *[(v, s) for v, s in output_vars.items()])
        result_dt.declare("halted")
        result_sort = result_dt.create()
    elif len(output_vars) == 1:
        result_sort = next(iter(output_vars.values()))
    else:
        result_dt = z3.Datatype(f"PResult_{plan_name}")
        result_dt.declare("result", *[(v, s) for v, s in output_vars.items()])
        result_sort = result_dt.create()

    result = z3.Const("$__result__", result_sort)

    # --- precondition: conjunction of input constraints -----------------------
    # Build substitution pairs: internal_var -> param for ALL input vars at once.
    subst_pairs = []
    for i, vname in enumerate(input_names):
        subst_pairs.append((z3.Const(vname, params[i].sort()), params[i]))

    pre_parts: list[z3.BoolRef] = []
    for i, vname in enumerate(input_names):
        if vname in plan.input_constraints:
            renamed = z3.substitute(plan.input_constraints[vname], *subst_pairs)
            pre_parts.append(renamed)
    # Deduplicate (multi-variable requires appear under each variable key)
    seen = set()
    unique_pre: list[z3.BoolRef] = []
    for p in pre_parts:
        key = p.sexpr()
        if key not in seen:
            seen.add(key)
            unique_pre.append(p)
    pre = z3.And(*unique_pre) if unique_pre else z3.BoolVal(True)

    # --- postcondition ---------------------------------------------------------
    # When ensures clauses are provided, use them directly as the accepted-
    # branch postcondition.  Otherwise use True (no guarantees) since the
    # derived value summaries reference intermediate variables that are not
    # available in parent plans.
    post_parts: list[z3.BoolRef] = []

    if plan.ensures:
        ens_preds: list[z3.BoolRef] = []
        for ens_expr in plan.ensures:
            ens = ens_expr
            # Substitute output variables with $__result__ accessors
            for idx, (ovar, osort) in enumerate(output_vars.items()):
                internal_v = z3.Const(ovar, osort)
                if has_halting:
                    replacement = result_sort.accessor(0, idx)(result)
                elif len(output_vars) == 1:
                    replacement = result
                else:
                    replacement = result_sort.accessor(0, idx)(result)
                ens = z3.substitute(ens, (internal_v, replacement))
            # Substitute input variables with params
            for j, iname in enumerate(input_names):
                iv = z3.Const(iname, params[j].sort())
                ens = z3.substitute(ens, (iv, params[j]))
            ens_preds.append(ens)

        if has_halting:
            recognizer = result_sort.recognizer(0)  # is_accepted
            post_parts.append(z3.And(recognizer(result), *ens_preds))
        else:
            post_parts.append(z3.And(*ens_preds))
    else:
        # No ensures: postcondition is True (no guarantees beyond acceptance)
        if has_halting:
            recognizer = result_sort.recognizer(0)  # is_accepted
            post_parts.append(recognizer(result))
        else:
            post_parts.append(z3.BoolVal(True))

    if has_halting:
        halted_recognizer = result_sort.recognizer(1)  # is_halted
        post_parts.append(halted_recognizer(result))

    if not post_parts:
        post = z3.BoolVal(True)
    elif len(post_parts) == 1:
        post = post_parts[0]
    else:
        post = z3.Or(*post_parts)

    contract = ActionContract(
        params=tuple(params),
        result=result,
        pre=z3.simplify(pre),
        post=z3.simplify(post),
    )
    return contract, result_sort


