"""LLM-assisted contract suggestion for tools with weak contracts.

Given a ToolRegistry, inspects tools that have ``"placeholder"`` or
``"type-inferred"`` contracts and uses the LLM to suggest ``pre``/``post``
DSL expression strings.

Usage::

    from soteria.utils.contract_suggester import suggest_contracts
    from soteria.api import configure_lm

    configure_lm("anthropic/claude-sonnet-4-20250514")
    suggestions = suggest_contracts(tool_registry)
    for s in suggestions:
        print(f"{s['tool']}: pre={s['pre']}, post={s['post']}")
"""

from __future__ import annotations

from typing import Any, get_args, get_origin

import dspy
from loguru import logger

from soteria.utils.schemas import ToolDef
from soteria.utils.z3_eval import type_to_str


class _ContractSignature(dspy.Signature):
    """Suggest pre/postcondition DSL expressions for a tool."""

    tool_info: str = dspy.InputField(
        desc="Tool name, description, parameters with types, return type, and field schemas."
    )
    contract_guidelines: str = dspy.InputField(
        desc="Guidelines for writing contracts in the plan DSL."
    )
    pre: str = dspy.OutputField(
        desc=(
            "Precondition DSL expression. Must be a boolean expression over "
            "the tool's parameter names. Use 'true' if no precondition applies."
        )
    )
    post: str = dspy.OutputField(
        desc=(
            "Postcondition DSL expression. Must be a boolean expression over "
            "the tool's parameter names and '$__result__'. "
            "Use 'true' if no postcondition can be inferred."
        )
    )
    reasoning: str = dspy.OutputField(
        desc="Brief explanation of why these contracts are appropriate."
    )


_INSTRUCTIONS = """\
You are suggesting pre/postcondition contracts for a tool in the Soteria framework.

## DSL Expression Syntax
- Boolean operators: AND, OR, NOT
- Comparison: ==, !=, <, >, <=, >=
- String params: `param != ''` for non-empty
- List params: `seq_len(param) >= N` for length, `seq_all(x -> pred(x), list)` for element-wise
- Result variable: `$__result__` refers to the tool's return value
- Field access: `$__result__.field_name` for structured return types
- Conditional: `ite(cond, then, else)`
- Tuple fields: accessed as `.field0`, `.field1`, etc. (NOT `._f_0`)

## Solver Limitations — IMPORTANT
- **Do NOT use `seq_all`, `seq_map`, `seq_any`, or `seq_count` in postconditions**
  for tools that return lists. These create universally quantified formulas that
  cause Z3 solver timeouts during path condition computation. Use 'true' for
  list-returning tools unless you can write a postcondition without list HOFs
  (e.g., `seq_len($__result__) >= 0` is fine but tautological).
- **Do NOT write tautological postconditions for bool-returning tools** like
  `$__result__ == true OR $__result__ == false` — this is always true for booleans
  and adds no value. Use 'true' instead.

## Guidelines
- **Preconditions**: What must be true of the inputs for the tool to succeed?
  Think about: non-empty strings, valid ranges, required fields, logical relationships between params.
- **Postconditions**: What does the tool guarantee about its output?
  Think about: return type properties, relationships between input and output (e.g., output.id == input.id),
  and observable effects (e.g., status changes).
- Be conservative: only assert properties you are confident hold.
- Use 'true' when nothing meaningful can be inferred.
- Do NOT invent field names — only use fields listed in the type schemas section.
- For tools returning strings: `$__result__ != ''` is useful when the tool always returns a non-empty string.
- For tools returning lists: prefer 'true' (see solver limitations above).
- For tools returning booleans: prefer 'true' (see solver limitations above).
"""


def _safe_type_str(ty) -> str:
    """Convert a type to its DSL string, returning repr on failure."""
    if isinstance(ty, str):
        return ty
    try:
        return type_to_str(ty)
    except (ValueError, TypeError):
        return repr(ty)


def _extract_model_schema(ty, label: str) -> str | None:
    """Extract field schema string for a data model type.

    Returns a formatted string like:
        label (TypeName): { field1: str, field2: int }

    Returns None if ty is not a data model or extraction fails.
    """
    from soteria.utils.data_model_transformer import _is_data_model, _extract_fields

    if not isinstance(ty, type) or not _is_data_model(ty):
        return None
    try:
        fields = _extract_fields(ty)
        field_strs = ", ".join(f"{fn}: {_safe_type_str(ft)}" for fn, ft in fields)
        return f"  {label} ({_safe_type_str(ty)}): {{ {field_strs} }}"
    except Exception:
        return None


def _extract_inner_types(ty) -> list[tuple[str, type]]:
    """Extract inner types from generic types like list[X] or tuple[X, Y].

    Returns a list of (label, inner_type) pairs suitable for schema extraction.
    """
    origin = get_origin(ty)
    args = get_args(ty)
    if not args:
        return []

    results = []
    if origin is list:
        # list[X] — extract element type
        results.append(("element", args[0]))
    elif origin is tuple:
        # tuple[X, Y, ...] — extract each component
        for i, arg in enumerate(args):
            results.append((f"field{i}", arg))
    return results


def _format_tool_info(td: ToolDef) -> str:
    """Format a ToolDef into a readable string for the LLM.

    Includes data model field schemas when parameter or return types are
    Pydantic models or dataclasses, so the LLM can write valid field
    access expressions.  Also extracts element schemas from list[Model]
    and component schemas from tuple[Model, ...] types.
    """
    params_str = ", ".join(
        f"{p.name}: {_safe_type_str(p.type)}"
        for p in td.parameters
    )
    result_type = "unknown"
    if td.contract_def and td.contract_def.result_type:
        result_type = _safe_type_str(td.contract_def.result_type)

    info = f"Tool: {td.name}\n"
    info += f"Description: {td.description}\n"
    info += f"Parameters: ({params_str})\n"
    info += f"Return type: {result_type}\n"

    # Include field schemas for data model types
    schemas: list[str] = []

    # Parameter schemas (direct and nested)
    for p in td.parameters:
        schema = _extract_model_schema(p.type, p.name)
        if schema:
            schemas.append(schema)
        # Also check inner types (e.g., list[Passenger] -> Passenger schema)
        for inner_label, inner_ty in _extract_inner_types(p.type):
            inner_schema = _extract_model_schema(inner_ty, f"{p.name}.{inner_label}")
            if inner_schema:
                schemas.append(inner_schema)

    # Result type schemas (direct, list element, tuple components)
    if td.contract_def and td.contract_def.result_type:
        rt = td.contract_def.result_type
        schema = _extract_model_schema(rt, "$__result__")
        if schema:
            schemas.append(schema)
        # Extract inner types for list[Model] or tuple[Model, ...]
        for inner_label, inner_ty in _extract_inner_types(rt):
            inner_schema = _extract_model_schema(inner_ty, f"$__result__.{inner_label}")
            if inner_schema:
                schemas.append(inner_schema)
            # Recurse one more level for list[tuple[X, Y]] or tuple[list[X], ...]
            for nested_label, nested_ty in _extract_inner_types(inner_ty):
                nested_schema = _extract_model_schema(
                    nested_ty, f"$__result__.{inner_label}.{nested_label}"
                )
                if nested_schema:
                    schemas.append(nested_schema)

    if schemas:
        info += "Type schemas:\n" + "\n".join(schemas) + "\n"

    # Show existing contract (so LLM knows what's already there)
    if td.contract_def:
        source_label = getattr(td, "contract_source", None) or "unknown"
        if td.contract_def.pre and td.contract_def.pre != "true":
            info += f"Current precondition ({source_label}): {td.contract_def.pre}\n"
        if td.contract_def.post and td.contract_def.post != "true":
            info += f"Current postcondition ({source_label}): {td.contract_def.post}\n"

    return info


def apply_suggestions(
    suggestions: list[dict[str, Any]],
    tool_registry,
) -> int:
    """Apply contract suggestions back to the tool registry.

    Updates ``contract_def.pre`` and ``contract_def.post`` on each tool
    and sets ``contract_source`` to ``"llm-suggested"``.  Skips
    suggestions where both ``pre`` and ``post`` are None (LLM errors),
    and skips tautological suggestions where both are ``"true"``.

    Each suggested expression is validated by parsing it against the
    tool's parameter environment before applying.  Invalid expressions
    are logged and skipped.

    Returns the number of tools updated.
    """
    from soteria.utils.expr_parser import parse_expr
    from soteria.utils.z3_eval import type_to_str as _type_to_str

    applied = 0
    for s in suggestions:
        if s["pre"] is None and s["post"] is None:
            continue
        td = tool_registry.defs.get(s["tool"])
        if td is None or td.contract_def is None:
            continue

        new_pre = s.get("pre")
        new_post = s.get("post")

        # Skip tautological suggestions that don't strengthen the contract
        pre_useful = new_pre and new_pre != "true"
        post_useful = new_post and new_post != "true"
        if not pre_useful and not post_useful:
            continue

        # Build a type environment for validation
        env = {}
        for p in td.contract_def.params:
            try:
                from soteria.utils.registry import type_str_to_sort
                sort = type_str_to_sort(p.type, tool_registry.nominal_ctx)
                env[p.name] = sort
            except (ValueError, TypeError):
                pass

        # Validate and apply pre
        if pre_useful:
            try:
                parse_expr(new_pre, env, {})
                td.contract_def.pre = new_pre
            except Exception as exc:
                logger.warning(
                    f"[apply_suggestions] Skipping invalid pre for '{s['tool']}': "
                    f"{new_pre!r} — {exc}"
                )
                pre_useful = False

        # Validate and apply post (add $__result__ to env)
        if post_useful:
            post_env = dict(env)
            try:
                rt = td.contract_def.result_type
                result_sort = type_str_to_sort(rt, tool_registry.nominal_ctx)
                post_env["$__result__"] = result_sort
            except (ValueError, TypeError):
                pass
            try:
                parse_expr(new_post, post_env, {})
                td.contract_def.post = new_post
            except Exception as exc:
                logger.warning(
                    f"[apply_suggestions] Skipping invalid post for '{s['tool']}': "
                    f"{new_post!r} — {exc}"
                )
                post_useful = False

        if pre_useful or post_useful:
            td.contract_source = "llm-suggested"
            applied += 1

    return applied


def suggest_contracts(
    tool_registry,
    *,
    tools: list[str] | None = None,
    include_type_inferred: bool = True,
    auto_apply: bool = False,
    lm: dspy.LM | None = None,
) -> list[dict[str, Any]]:
    """Suggest pre/postcondition contracts for tools with weak contracts.

    Parameters
    ----------
    tool_registry : ToolRegistry
        Registry containing tool definitions.
    tools : list[str] | None
        Specific tool names to suggest for. If None, suggests for all
        tools with weak contracts (placeholder, type-inferred, or
        explicit source with trivial post="true").
    include_type_inferred : bool
        If True, also suggest for tools with type-inferred contracts
        (they already have basic preconditions but may benefit from
        postconditions). If False, only suggest for placeholders.
    auto_apply : bool
        If True, automatically apply the suggestions back to the tool
        registry via :func:`apply_suggestions`.
    lm : dspy.LM | None
        Language model to use. Falls back to the global default.

    Returns
    -------
    list[dict]
        Each dict has: tool, pre, post, reasoning, current_source.
    """
    predict = dspy.Predict(_ContractSignature, lm=lm)
    weak_sources = {"placeholder"}
    if include_type_inferred:
        weak_sources.add("type-inferred")

    targets: list[ToolDef] = []
    for name, td in tool_registry.defs.items():
        if tools is not None:
            # Explicit tool list: include if named, regardless of source
            if name in tools:
                targets.append(td)
        else:
            # Auto-detect: weak source OR explicit source with trivial post
            source = td.contract_source or "placeholder"
            has_trivial_post = (
                td.contract_def is not None
                and td.contract_def.post in ("true", None)
            )
            if source in weak_sources or has_trivial_post:
                targets.append(td)

    if not targets:
        logger.info("All tools have explicit contracts — nothing to suggest.")
        return []

    suggestions: list[dict[str, Any]] = []
    for td in targets:
        tool_info = _format_tool_info(td)
        logger.info(f"[ContractSuggester] Suggesting contracts for '{td.name}'...")
        try:
            result = predict(
                tool_info=tool_info,
                contract_guidelines=_INSTRUCTIONS,
            )
            suggestions.append({
                "tool": td.name,
                "pre": result.pre.strip(),
                "post": result.post.strip(),
                "reasoning": result.reasoning.strip(),
                "current_source": td.contract_source,
            })
            logger.info(
                f"[ContractSuggester] {td.name}:\n"
                f"  pre:  {result.pre.strip()}\n"
                f"  post: {result.post.strip()}\n"
                f"  why:  {result.reasoning.strip()}"
            )
        except Exception as exc:
            logger.warning(f"[ContractSuggester] Failed for '{td.name}': {exc}")
            suggestions.append({
                "tool": td.name,
                "pre": None,
                "post": None,
                "reasoning": f"Error: {exc}",
                "current_source": td.contract_source,
            })

    if auto_apply:
        applied = apply_suggestions(suggestions, tool_registry)
        logger.info(f"[ContractSuggester] Auto-applied {applied} contract suggestions.")

    return suggestions
