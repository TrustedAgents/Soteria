"""Python AST-based plan parser — parses restricted Python into PlanDef structures.

Plans are written as valid Python functions and parsed via ``ast.parse()``.
An AST walker extracts plan structure and converts Python expressions to DSL
strings consumed by the existing ``parse_expr_with_axioms()``.

Public API
----------
parse_plans_py(source: str) -> dict[str, PlanDef]
"""
from __future__ import annotations

import ast
import copy
from typing import Any

from soteria.utils.schemas import (
    ForeachDef, LLMEvalDef, LLMEvalOutputDef,
    PlanDef, SubPlanCallDef, TransitionDef,
)

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

def _error(msg: str, node: ast.AST, source: str) -> ValueError:
    """Create a ValueError with source location context."""
    lines = source.splitlines()
    lineno = getattr(node, "lineno", 0)
    col = getattr(node, "col_offset", 0)
    line_text = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
    return ValueError(
        f"Line {lineno}: {msg}\n"
        f"  {line_text}\n"
        f"  {' ' * col}^"
    )


class _BatchCollector:
    """Accumulates structural parse errors so one retry can surface them all.

    Each entry records a context label (e.g. ``plan 'main' > state 'process_1'
    > branch 'if len(...) >= 1'``) and the original :class:`ValueError` from
    :func:`_error`.  The parse entry point calls :meth:`raise_if_any` at the
    end; if any errors accumulated, a single combined :class:`ValueError` is
    raised so every site is surfaced to the planner in one round.

    Callers use :meth:`scope` to push a prefix — e.g. ``plan 'main' > `` —
    onto the label for all errors recorded within that ``with`` block, so
    downstream layers (``_parse_state_body``, ``_collect_if_branches``,
    ``_parse_invoke_match``) only need to think about their own local
    context.
    """

    def __init__(self) -> None:
        self.errors: list[tuple[str, ValueError]] = []
        self._prefix: str = ""
        # (label, stringified-exc) for dedup.  Prevents a structural
        # error that fires both at branch-level and at state-level (e.g.
        # if a future structural check is added after _collect_if_branches
        # instead of before) from being reported twice.
        self._seen: set[tuple[str, str]] = set()

    def record(self, context: str, exc: ValueError) -> None:
        if context:
            label = f"{self._prefix}{context}"
        else:
            # Empty context — use just the active prefix, minus its trailing
            # separator.  Produces ``plan 'p'`` instead of ``plan 'p' > `` for
            # errors recorded directly at an enclosing scope.
            label = self._prefix.rstrip().rstrip(">").rstrip() or "<plan>"
        key = (label, str(exc))
        if key in self._seen:
            return
        self._seen.add(key)
        self.errors.append((label, exc))

    def scope(self, prefix: str) -> "_CollectorScope":
        """Context manager pushing *prefix* onto future ``record`` labels."""
        return _CollectorScope(self, prefix)

    def raise_if_any(self) -> None:
        if not self.errors:
            return
        n = len(self.errors)
        header = f"Parse error: {n} issue{'s' if n > 1 else ''} found\n\n"
        body = "\n\n".join(
            f"{i}. [{ctx}]\n{exc}" for i, (ctx, exc) in enumerate(self.errors, 1)
        )
        raise ValueError(header + body)


class _CollectorScope:
    """Context manager that temporarily extends ``_BatchCollector._prefix``."""

    __slots__ = ("_collector", "_suffix", "_saved")

    def __init__(self, collector: _BatchCollector, suffix: str) -> None:
        self._collector = collector
        self._suffix = suffix
        self._saved = ""

    def __enter__(self) -> _BatchCollector:
        self._saved = self._collector._prefix
        self._collector._prefix = self._saved + self._suffix
        return self._collector

    def __exit__(self, exc_type, exc, tb) -> None:
        self._collector._prefix = self._saved


# ---------------------------------------------------------------------------
# Expression conversion: Python AST → DSL string
# ---------------------------------------------------------------------------

# Comparison operator mapping
_CMP_OPS = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
}

# Binary operator mapping
_BIN_OPS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Mod: "%",
}

def normalize_expr_string(text: str) -> str:
    """Convert a Python expression *string* to DSL-compatible form.

    This handles ensures strings and other cases where the LLM writes
    Python syntax inside a string literal that will be parsed by the
    DSL expression parser.  Uses ``ast.parse`` + ``_ast_to_dsl`` to
    perform the conversion.

    If the string cannot be parsed as a Python expression (e.g. it
    already uses DSL syntax like ``seq_map(x -> ...)``), it is returned
    unchanged.
    """
    text = text.strip()
    if not text:
        return text
    try:
        tree = ast.parse(text, mode="eval")
        return _ast_to_dsl(tree.body, text)
    except SyntaxError:
        # Not valid Python (may already be DSL syntax) — return as-is
        return text


# Mapping of Python function names to DSL equivalents
_FUNC_RENAMES = {
    "fold": "seq_fold_left",
    "foldi": "seq_fold_lefti",
    "at_most": "count_at_most",
    "at_least": "count_at_least",
    "exactly": "count_equals",
}


def _ast_to_dsl(node: ast.expr, source: str) -> str:
    """Convert a Python AST expression node to a DSL expression string.

    Recursively walks the AST and produces a string compatible with
    ``parse_expr_with_axioms()``.  Python-specific constructs (``len()``,
    list literals, comprehensions, ternary, ``in``) are converted to their
    DSL equivalents.  DSL-native function calls pass through unchanged.
    """
    match node:
        # -- Boolean operators --
        case ast.BoolOp(op=ast.And(), values=vals):
            parts = [_ast_to_dsl(v, source) for v in vals]
            return " AND ".join(f"({p})" if " OR " in p else p for p in parts)
        case ast.BoolOp(op=ast.Or(), values=vals):
            parts = [_ast_to_dsl(v, source) for v in vals]
            return " OR ".join(f"({p})" if " AND " in p else p for p in parts)
        case ast.UnaryOp(op=ast.Not(), operand=x):
            inner = _ast_to_dsl(x, source)
            return f"NOT ({inner})" if " AND " in inner or " OR " in inner else f"NOT {inner}"
        case ast.UnaryOp(op=ast.USub(), operand=x):
            return f"-{_ast_to_dsl(x, source)}"

        # -- Comparisons (including `in` / `not in`) --
        case ast.Compare(left=left, ops=ops, comparators=comps):
            return _convert_compare(left, ops, comps, source)

        # -- Binary operators --
        case ast.BinOp(left=l, op=op, right=r):
            op_str = _BIN_OPS.get(type(op))
            if op_str is None:
                return ast.get_source_segment(source, node) or ast.unparse(node)
            left_s = _ast_to_dsl(l, source)
            right_s = _ast_to_dsl(r, source)
            return f"{left_s} {op_str} {right_s}"

        # -- len(x) → seq_len(x) --
        case ast.Call(func=ast.Name(id="len"), args=[arg]) if not node.keywords:
            return f"seq_len({_ast_to_dsl(arg, source)})"

        # -- all(pred for x in s) → seq_all(x -> pred, s) --
        case ast.Call(func=ast.Name(id="all"), args=[gen]) if isinstance(gen, ast.GeneratorExp):
            return _convert_generator_builtin("seq_all", gen, source)
        # -- any(pred for x in s) → seq_any(x -> pred, s) --
        case ast.Call(func=ast.Name(id="any"), args=[gen]) if isinstance(gen, ast.GeneratorExp):
            return _convert_generator_builtin("seq_any", gen, source)

        # -- s.startswith(prefix) → seq_prefixof(prefix, s) --
        case ast.Call(func=ast.Attribute(value=obj, attr="startswith"), args=[prefix]):
            return f"seq_prefixof({_ast_to_dsl(prefix, source)}, {_ast_to_dsl(obj, source)})"

        # -- s.endswith(suffix) → seq_suffixof(suffix, s) --
        case ast.Call(func=ast.Attribute(value=obj, attr="endswith"), args=[suffix]):
            return f"seq_suffixof({_ast_to_dsl(suffix, source)}, {_ast_to_dsl(obj, source)})"

        # -- d.get(k, default) → dict_get_or(d, k, default) --
        case ast.Call(func=ast.Attribute(value=obj, attr="get"), args=args) if len(args) == 2:
            d = _ast_to_dsl(obj, source)
            k = _ast_to_dsl(args[0], source)
            default = _ast_to_dsl(args[1], source)
            return f"dict_get_or({d}, {k}, {default})"

        # -- Renamed function calls with lambda binders --
        case ast.Call(func=ast.Name(id=fname), args=args) if fname in _FUNC_RENAMES:
            return _convert_lambda_call(fname, args, node, source)

        # -- Generic function calls (pass through) --
        case ast.Call(func=func_node, args=args, keywords=kwargs):
            return _convert_generic_call(func_node, args, kwargs, source)

        # -- List literal → make_seq(...) --
        case ast.List(elts=elts):
            if not elts:
                return "make_seq()"
            items = ", ".join(_ast_to_dsl(e, source) for e in elts)
            return f"make_seq({items})"

        # -- List comprehension → seq_map(x -> body, s) --
        case ast.ListComp(elt=body, generators=gens):
            if len(gens) != 1:
                raise _error(
                    "Multi-generator list comprehensions are not supported. "
                    "Use a single 'for ... in ...' clause.",
                    node, source,
                )
            gen = gens[0]
            if gen.ifs:
                raise _error(
                    "Filtered list comprehensions ([x for x in s if cond]) are not supported. "
                    "Rewrite as:  [body if cond else default for x in s]",
                    node, source,
                )
            target = gen.target
            if not isinstance(target, ast.Name):
                raise _error(
                    "List comprehension target must be a simple variable name",
                    target, source,
                )
            var = target.id
            iter_s = _ast_to_dsl(gen.iter, source)
            body_s = _ast_to_dsl(body, source)
            return f"seq_map({var} -> {body_s}, {iter_s})"

        # -- Ternary: a if c else b → ite(c, a, b) --
        case ast.IfExp(test=test, body=body, orelse=orelse):
            c = _ast_to_dsl(test, source)
            a = _ast_to_dsl(body, source)
            b = _ast_to_dsl(orelse, source)
            return f"ite({c}, {a}, {b})"

        # -- Attribute access: x.field --
        case ast.Attribute(value=obj, attr=field):
            return f"{_ast_to_dsl(obj, source)}.{field}"

        # -- Subscript: x[i] or x['key'] --
        case ast.Subscript(value=obj, slice=sl):
            # Negative integer literal: s[-n] → from-end indexing
            if (isinstance(sl, ast.UnaryOp) and isinstance(sl.op, ast.USub)
                    and isinstance(sl.operand, ast.Constant)
                    and isinstance(sl.operand.value, int)):
                obj_s = _ast_to_dsl(obj, source)
                n = sl.operand.value
                if n == 1:
                    return f"seq_last({obj_s})"
                return f"{obj_s}[seq_len({obj_s}) - {n}]"
            obj_s = _ast_to_dsl(obj, source)
            idx_s = _ast_to_dsl(sl, source)
            return f"{obj_s}[{idx_s}]"

        # -- Literals --
        case ast.Constant(value=v):
            if isinstance(v, bool):
                return "true" if v else "false"
            if isinstance(v, str):
                # Use Python's repr() to correctly handle embedded quotes,
                # backslashes, and other escape sequences. repr picks
                # single or double quotes based on the content — both are
                # accepted by the expression parser.
                return repr(v)
            if isinstance(v, (int, float)):
                return str(v)
            if v is None:
                return "$__none__"
            return ast.get_source_segment(source, node) or ast.unparse(node)

        # -- Variable reference --
        case ast.Name(id=name):
            return name

        # -- Parenthesized expressions are transparent in AST --

        # -- Explicit rejections for unsupported Python constructs --
        case ast.Set():
            raise _error(
                "Set literals like {1, 2, 3} are not supported in plan expressions. "
                "Use a list literal: [1, 2, 3].",
                node, source,
            )
        case ast.Dict():
            raise _error(
                "Dict literals like {'a': 1} cannot be constructed in plan expressions. "
                "Dicts are only available as tool return values or data model fields.",
                node, source,
            )
        case ast.JoinedStr():
            raise _error(
                "f-strings are not supported in plan expressions. "
                "Use plain string literals or pass structured arguments to the tool.",
                node, source,
            )
        case ast.NamedExpr():
            raise _error(
                "The walrus operator (:=) is not supported in plan expressions. "
                "Split it into a separate assignment.",
                node, source,
            )
        case ast.Slice():
            raise _error(
                "Slice syntax (s[a:b]) is not supported. Use seq_extract(s, offset, length) "
                "or a single-index access s[i].",
                node, source,
            )
        case ast.Starred():
            raise _error(
                "Starred/unpacking syntax (*args) is not supported in plan expressions.",
                node, source,
            )
        case ast.Lambda():
            raise _error(
                "Bare lambdas are only allowed as the first argument of fold(), "
                "at_most(), at_least(), or exactly(). "
                "For other filtering/mapping, use a list comprehension: [body for x in s].",
                node, source,
            )
        case ast.GeneratorExp():
            raise _error(
                "Generator expressions are only allowed as the sole argument of "
                "all(...) or any(...). For other cases use a list comprehension.",
                node, source,
            )
        case ast.SetComp() | ast.DictComp():
            raise _error(
                "Set and dict comprehensions are not supported. "
                "Use a list comprehension [body for x in s] instead.",
                node, source,
            )
        case ast.Yield() | ast.YieldFrom() | ast.Await():
            raise _error(
                "yield/await are not supported in plan expressions.",
                node, source,
            )

        # -- Fallback: unrecognized node — raise with details --
        case _:
            node_kind = type(node).__name__
            text = ast.get_source_segment(source, node) or ast.unparse(node)
            raise _error(
                f"Unsupported expression construct ({node_kind}): {text!r}. "
                f"Plan expressions must use the subset documented in plan_syntax.md.",
                node, source,
            )


def _convert_compare(
    left: ast.expr,
    ops: list[ast.cmpop],
    comps: list[ast.expr],
    source: str,
) -> str:
    """Convert an ast.Compare node to DSL string.

    Handles standard comparisons and ``in`` / ``not in``.
    Python chained comparisons (``a < b < c``) are expanded to
    ``a < b AND b < c``.
    """
    parts: list[str] = []
    prev = left
    for op, comp in zip(ops, comps):
        left_s = _ast_to_dsl(prev, source)
        right_s = _ast_to_dsl(comp, source)

        if isinstance(op, ast.In):
            # e in s → seq_contains(s, e)
            parts.append(f"seq_contains({right_s}, {left_s})")
        elif isinstance(op, ast.NotIn):
            # e not in s → NOT seq_contains(s, e)
            parts.append(f"NOT seq_contains({right_s}, {left_s})")
        else:
            op_str = _CMP_OPS.get(type(op))
            if op_str is None:
                return ast.unparse(ast.Compare(left=left, ops=ops, comparators=comps))
            parts.append(f"{left_s} {op_str} {right_s}")
        prev = comp

    if len(parts) == 1:
        return parts[0]
    return " AND ".join(parts)


def _convert_generator_builtin(
    dsl_name: str,
    gen: ast.GeneratorExp,
    source: str,
) -> str:
    """Convert ``all(pred for x in s)`` / ``any(...)`` to DSL."""
    if len(gen.generators) != 1:
        raise ValueError(
            f"{dsl_name}: only single-variable generator expressions are supported"
        )
    comp = gen.generators[0]
    if not isinstance(comp.target, ast.Name):
        raise ValueError(f"{dsl_name}: generator target must be a simple variable")
    var = comp.target.id
    iter_s = _ast_to_dsl(comp.iter, source)
    pred_s = _ast_to_dsl(gen.elt, source)
    return f"{dsl_name}({var} -> {pred_s}, {iter_s})"


def _convert_lambda_call(
    fname: str,
    args: list[ast.expr],
    node: ast.Call,
    source: str,
) -> str:
    """Convert ``fold(lambda acc, x: body, init, s)`` etc. to DSL.

    The first argument must be a lambda whose parameters become DSL binders.
    """
    dsl_name = _FUNC_RENAMES[fname]
    if not args or not isinstance(args[0], ast.Lambda):
        raise _error(
            f"'{fname}()' expects a lambda as the first argument, e.g. "
            f"{fname}(lambda x: expr, ...)",
            node, source,
        )
    lam: ast.Lambda = args[0]
    param_names = [a.arg for a in lam.args.args]
    body_s = _ast_to_dsl(lam.body, source)
    rest_args = ", ".join(_ast_to_dsl(a, source) for a in args[1:])
    binder = ", ".join(param_names) + " -> " + body_s
    return f"{dsl_name}({binder}, {rest_args})"


def _convert_generic_call(
    func_node: ast.expr,
    args: list[ast.expr],
    kwargs: list[ast.keyword],
    source: str,
) -> str:
    """Convert a generic function call, passing through DSL-native names."""
    # Build function name string
    if isinstance(func_node, ast.Name):
        func_s = func_node.id
    elif isinstance(func_node, ast.Attribute):
        func_s = f"{_ast_to_dsl(func_node.value, source)}.{func_node.attr}"
    else:
        func_s = _ast_to_dsl(func_node, source)

    # Keyword arguments are not supported inside plan expressions.
    # (call/invoke/llm_eval/for_each kwargs are handled in their dedicated
    # parsers, not via _ast_to_dsl.)
    if kwargs:
        kw = kwargs[0]
        raise _error(
            f"Keyword arguments (e.g. {kw.arg}=...) are not supported inside plan expressions. "
            f"Use positional arguments only.",
            kw.value, source,
        )

    parts = [_ast_to_dsl(a, source) for a in args]
    return f"{func_s}({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Type annotation conversion
# ---------------------------------------------------------------------------

def _annotation_to_type_str(node: ast.expr, source: str) -> str:
    """Convert a Python type annotation AST node to a DSL type string."""
    match node:
        case ast.Name(id="int"):
            return "int"
        case ast.Name(id="str"):
            return "str"
        case ast.Name(id="string"):
            return "string"
        case ast.Name(id="bool"):
            return "bool"
        case ast.Name(id="float"):
            return "real"
        case ast.Name(id="real"):
            return "real"
        case ast.Subscript(value=ast.Name(id="list"), slice=elem):
            return f"list[{_annotation_to_type_str(elem, source)}]"
        case ast.Subscript(value=ast.Name(id="dict"), slice=ast.Tuple(elts=[k, v])):
            return f"dict[{_annotation_to_type_str(k, source)}, {_annotation_to_type_str(v, source)}]"
        case ast.Subscript(value=ast.Name(id="Optional"), slice=elem):
            return f"Optional[{_annotation_to_type_str(elem, source)}]"
        case ast.Subscript(value=ast.Name(id="Literal")):
            return "str"
        case ast.Subscript(value=ast.Name(id=base_name)):
            raise _error(
                f"Unsupported parameterized type '{ast.unparse(node)}'; "
                f"only list[T], dict[K,V], Optional[T], and Literal[...] are supported",
                node, source,
            )
        case ast.Name(id=name):
            return name  # custom datatype — pass through
        case _:
            return ast.unparse(node)


# ---------------------------------------------------------------------------
# Call argument extraction
# ---------------------------------------------------------------------------

def _parse_arg(node: ast.expr, source: str) -> dict[str, Any]:
    """Convert a call argument to ``{"var": name}`` or ``{"literal": expr}``."""
    if isinstance(node, ast.Name):
        return {"var": node.id}
    return {"literal": _ast_to_dsl(node, source)}


# ---------------------------------------------------------------------------
# Helpers to detect domain-specific calls
# ---------------------------------------------------------------------------

def _is_call_to(node: ast.AST, name: str) -> bool:
    """Check if *node* is a Call to a function named *name*."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    )


def _is_call_to_any(node: ast.AST, names: set[str]) -> bool:
    """Check if *node* is a Call to any function in *names*."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
    )


def _get_call_name(node: ast.Call) -> str | None:
    """Extract the function name from a Call node, or None."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


_ACTION_CALLS = {"call", "invoke", "llm_eval", "for_each"}


def _is_action_stmt(stmt: ast.stmt) -> bool:
    """Return True if *stmt* is or contains an action (call/invoke/llm_eval/for_each/match-invoke)."""
    # Bare expression: call(...), invoke(...)
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return _is_call_to_any(stmt.value, _ACTION_CALLS)
    # Assignment: var = call(...), var = invoke(...), var = for_each(...)
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
        return _is_call_to_any(stmt.value, _ACTION_CALLS)
    # Annotated assignment: var: type = llm_eval(...)
    if isinstance(stmt, ast.AnnAssign) and stmt.value and isinstance(stmt.value, ast.Call):
        return _is_call_to_any(stmt.value, _ACTION_CALLS)
    # Match statement: match invoke(...)
    if isinstance(stmt, ast.Match) and isinstance(stmt.subject, ast.Call):
        return _is_call_to(stmt.subject, "invoke")
    return False


# ---------------------------------------------------------------------------
# Branch parsing
# ---------------------------------------------------------------------------

class _AliasRewriter(ast.NodeTransformer):
    """Rewrite every ``ast.Name(id=alias)`` to ``ast.Name(id='$__result__')``.

    Walks only Name nodes — does NOT descend into string literals
    (``ast.Constant(value=str)`` is not a Name) or attribute names
    (``attr`` is a plain str field, not a Name node). This makes
    alias rewriting lexically safe: an update like ``msg = 'res'``
    or a field access ``x.res`` won't be touched when the alias is ``res``.
    """

    def __init__(self, alias: str) -> None:
        self.alias = alias

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id == self.alias:
            return ast.copy_location(ast.Name(id='$__result__', ctx=node.ctx), node)
        return node


def _ast_to_dsl_with_alias(node: ast.expr, source: str, alias: str | None) -> str:
    """Convert *node* to a DSL string, rewriting any Name matching *alias*
    to the internal ``$__result__`` sentinel at the AST level.

    Using AST-level rewriting avoids a naive regex that would incorrectly
    match inside string literals (``'res'``) or attribute suffixes (``x.res``).
    """
    if alias is None:
        return _ast_to_dsl(node, source)
    rewritten = _AliasRewriter(alias).visit(copy.deepcopy(node))
    return _ast_to_dsl(rewritten, source)


def _fold_update_stmts(
    update: dict[str, str],
    update_stmts: list[tuple[int, ast.stmt]],
    result_alias: str | None,
    state_name: str,
    source: str,
    protected_names: frozenset[str] = frozenset(),
    update_py: dict[str, str] | None = None,
) -> None:
    """Fold post-action assignments into *update* in place.

    Handles ``var = expr`` and ``var: type = expr`` statements, running
    alias rewriting (so references to ``result_alias`` become the internal
    ``$__result__`` sentinel) and shadowing detection.  Used by every
    branch parser path — call/invoke, llm_eval, for_each — so post-action
    updates aren't silently dropped depending on which action was used.

    *protected_names* lists identifiers that must not be reassigned by a
    post-action update (e.g. the output names of an ``llm_eval`` — a
    later ``picked = 'x'`` would silently discard the model's output).
    *result_alias*, if given, is treated as an additional protected name
    and receives a more specific error message.
    """
    for _, stmt in update_stmts:
        if isinstance(stmt, ast.Assign):
            target = stmt.targets[0]
            if not isinstance(target, ast.Name):
                raise _error("Assignment target must be a simple variable", stmt, source)
            var_name = target.id
            _check_alias_shadowing(var_name, result_alias, state_name, stmt, source)
            _check_output_shadowing(var_name, protected_names, state_name, stmt, source)
            update[var_name] = _ast_to_dsl_with_alias(stmt.value, source, result_alias)
            if update_py is not None:
                update_py[var_name] = ast.unparse(stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value:
            target = stmt.target
            if not isinstance(target, ast.Name):
                raise _error("Assignment target must be a simple variable", stmt, source)
            var_name = target.id
            _check_alias_shadowing(var_name, result_alias, state_name, stmt, source)
            _check_output_shadowing(var_name, protected_names, state_name, stmt, source)
            update[var_name] = _ast_to_dsl_with_alias(stmt.value, source, result_alias)
            if update_py is not None:
                update_py[var_name] = ast.unparse(stmt.value)


def _check_output_shadowing(
    var_name: str,
    protected_names: frozenset[str],
    state_name: str,
    stmt: ast.stmt,
    source: str,
) -> None:
    """Raise if a post-action update reassigns an action-output name.

    Mirrors :func:`_check_alias_shadowing` but for sets of protected
    identifiers — used for llm_eval outputs where multiple names are
    claimed by the action in one go.
    """
    if var_name in protected_names:
        raise _error(
            f"In state '{state_name}': update '{var_name} = ...' would "
            f"silently overwrite the '{var_name}' output produced by the "
            f"preceding action (llm_eval / for_each / invoke).  The action's "
            f"value would be discarded.\n\n"
            f"Fix: rename the update target, or move the assignment into "
            f"a preceding or following @state.",
            stmt, source,
        )


def _check_alias_shadowing(
    var_name: str,
    result_alias: str | None,
    state_name: str,
    stmt: ast.stmt,
    source: str,
) -> None:
    """Raise if an update tries to overwrite the call/invoke result alias.

    When ``res = call(foo)`` captures a result, a later ``res = 5`` in the
    same branch would silently discard the captured result. This is almost
    certainly a bug; require the user to use a different variable name.
    """
    if result_alias is not None and var_name == result_alias:
        raise _error(
            f"In state '{state_name}': update '{var_name} = ...' shadows the "
            f"result alias from the preceding call/invoke — the captured "
            f"return value would be discarded.\n\n"
            f"Fix: capture the call result under a distinct name, then assign "
            f"the desired value to '{var_name}':\n"
            f"    raw = call(foo)\n"
            f"    {var_name} = raw.field   # or any expression using raw",
            stmt, source,
        )


def _parse_branch(
    source: str,
    state_name: str,
    guard: str | None,
    stmts: list[ast.stmt],
    collector: _BatchCollector | None = None,
    guard_py: str | None = None,
) -> TransitionDef | list[TransitionDef]:
    """Parse a sequence of statements in one branch into TransitionDef(s).

    Enforces: at most one action, ordering (action → updates → goto),
    and goto must be the last statement.

    When the branch body is an inline ``match invoke(...)``, *collector*
    is forwarded so per-case errors surface individually (e.g. one entry
    for a broken ``case accepted(...)`` and another for ``case halted()``)
    rather than being collapsed into a single branch-level entry.
    """
    if not stmts:
        raise _error(
            f"Empty branch in state '{state_name}'. Every branch must contain at least a goto().",
            stmts[0] if stmts else ast.parse("pass").body[0], source,
        )

    # --- Classify statements ---
    action_stmts: list[tuple[int, ast.stmt]] = []
    update_stmts: list[tuple[int, ast.stmt]] = []
    # Bare annotations (e.g. `x: int`) declare types without a value.
    # Used for multi-output llm_eval: types are declared before tuple unpacking.
    type_decls: dict[str, ast.expr] = {}
    goto_stmt: ast.stmt | None = None
    goto_idx: int = -1

    for i, stmt in enumerate(stmts):
        if isinstance(stmt, ast.Expr) and _is_call_to(stmt.value, "goto"):
            goto_stmt = stmt
            goto_idx = i
        elif _is_action_stmt(stmt):
            action_stmts.append((i, stmt))
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is None:
            # Bare annotation: `x: Type` — type declaration only (no assignment)
            if not isinstance(stmt.target, ast.Name):
                raise _error(
                    f"Bare type annotation target must be a simple variable name",
                    stmt, source,
                )
            type_decls[stmt.target.id] = stmt.annotation
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            update_stmts.append((i, stmt))
        elif isinstance(stmt, ast.Match):
            # match invoke(...) is an action
            action_stmts.append((i, stmt))
        elif isinstance(stmt, ast.If):
            raise _error(
                f"Nested if/elif/else inside a branch in state '{state_name}' is not allowed. "
                f"The if/elif/else must be the top-level construct in the @state body.\n\n"
                f"Fix: split the logic into a separate @state function. "
                f"Move the if/elif/else into its own state, and goto() to it from here.",
                stmt, source,
            )
        else:
            raise _error(
                f"Unsupported statement in state '{state_name}'. "
                f"Only call(), invoke(), llm_eval(), for_each(), variable assignments, "
                f"and goto() are allowed inside state branches.",
                stmt, source,
            )

    # --- Special case: branch is solely a `match invoke(...)` ---
    # gotos live inside each case body, so skip the top-level goto check
    if (len(action_stmts) == 1 and not update_stmts
            and isinstance(action_stmts[0][1], ast.Match)
            and goto_stmt is None):
        match_node = action_stmts[0][1]
        return _parse_invoke_match(
            source, state_name, guard, match_node, collector, guard_py=guard_py,
        )

    # --- Validate goto ---
    if goto_stmt is None:
        raise _error(
            f"Missing goto() in state '{state_name}'. Every branch must end with goto(state_name).",
            stmts[-1], source,
        )
    if goto_idx != len(stmts) - 1:
        raise _error(
            f"goto() must be the last statement in state '{state_name}'. "
            f"Move goto() to the end of the branch.",
            stmts[goto_idx + 1], source,
        )

    # --- Validate one-action rule ---
    if len(action_stmts) > 1:
        action_lines = "\n".join(
            f"  Line {s.lineno}: {ast.unparse(s)}" for _, s in action_stmts
        )
        # Generate fix suggestion with intermediate states
        fix_parts = []
        for j, (_, s) in enumerate(action_stmts):
            sname = state_name if j == 0 else f"{state_name}_{j + 1}"
            nxt = f"{state_name}_{j + 2}" if j < len(action_stmts) - 1 else _extract_goto_target(goto_stmt, source)
            fix_parts.append(f"    @state\n    def {sname}():\n        {ast.unparse(s)}\n        goto({nxt})")
        fix = "\n\n".join(fix_parts)
        raise _error(
            f"Multiple actions in state '{state_name}'. Each branch may contain "
            f"at most one call/invoke/llm_eval/for_each.\n\n"
            f"Found:\n{action_lines}\n\n"
            f"Fix — split into separate states:\n\n{fix}",
            action_stmts[1][1], source,
        )

    # --- Validate ordering: action before updates ---
    if action_stmts and update_stmts:
        action_idx = action_stmts[0][0]
        first_update_idx = update_stmts[0][0]
        if first_update_idx < action_idx:
            raise _error(
                f"Variable updates must come after the tool call in state '{state_name}'. "
                f"Move the assignment after the call/invoke.",
                update_stmts[0][1], source,
            )

    # --- Extract goto target ---
    dst = _extract_goto_target(goto_stmt, source)

    # --- Handle match invoke (returns list) ---
    if action_stmts and isinstance(action_stmts[0][1], ast.Match):
        # A `match invoke(...)` block carries its own per-case gotos and
        # per-case updates.  Any branch-level statements around it are
        # ambiguous at best (pre-match updates violate the "after action"
        # rule) and lost data at worst (post-match updates silently drop
        # because the case transitions diverge first).  Require the
        # solo-match form explicitly.
        match_node = action_stmts[0][1]
        if update_stmts or goto_stmt is not None:
            # Report the first offending statement with location context.
            offending = update_stmts[0][1] if update_stmts else goto_stmt
            raise _error(
                f"In state '{state_name}': statements at branch level alongside "
                f"'match invoke(...)' are not allowed — each case has its own "
                f"updates and goto(), so branch-level additions would be "
                f"silently dropped.\n\n"
                f"Fix: move the assignment or goto() into the appropriate "
                f"'case accepted(...)' / 'case halted()' body, or split into "
                f"a new @state that the case goto()s to.",
                offending, source,
            )
        return _parse_invoke_match(
            source, state_name, guard, match_node, collector, guard_py=guard_py,
        )

    # --- Handle llm_eval ---
    if action_stmts:
        _, action_node = action_stmts[0]
        # Single-output: var: type = llm_eval(...)
        if isinstance(action_node, ast.AnnAssign) and action_node.value and _is_call_to(action_node.value, "llm_eval"):
            return _parse_llm_eval(
                source, state_name, guard, action_node, dst,
                type_decls=type_decls, update_stmts=update_stmts, guard_py=guard_py,
            )
        # Multi-output: var1, var2 = llm_eval(...) with preceding bare annotations
        if isinstance(action_node, ast.Assign) and _is_call_to(action_node.value, "llm_eval"):
            target = action_node.targets[0]
            if isinstance(target, ast.Tuple):
                return _parse_llm_eval(
                    source, state_name, guard, action_node, dst,
                    type_decls=type_decls, update_stmts=update_stmts, guard_py=guard_py,
                )
            raise _error(
                "llm_eval output must have a type annotation. Use either:\n"
                "  (single) var: str = llm_eval(...)\n"
                "  (multi)  var1: str\n"
                "           var2: int\n"
                "           var1, var2 = llm_eval(...)",
                action_node, source,
            )

    # --- Handle for_each ---
    if action_stmts:
        _, action_node = action_stmts[0]
        if isinstance(action_node, ast.Assign) and _is_call_to(action_node.value, "for_each"):
            target = action_node.targets[0]
            if not isinstance(target, ast.Name):
                raise _error("for_each() must be assigned to a simple variable", action_node, source)
            return _parse_foreach(
                source, state_name, guard, target.id, action_node.value, dst,
                update_stmts=update_stmts, guard_py=guard_py,
            )
        if isinstance(action_node, ast.Expr) and _is_call_to(action_node.value, "for_each"):
            raise _error(
                "for_each() must be assigned to a variable to capture results, e.g. "
                "results = for_each(...)",
                action_node, source,
            )

    # --- Standard transition: optional call/invoke + updates + goto ---
    action: str = "noop"
    args: list[dict[str, Any]] = []
    update: dict[str, str] = {}
    result_alias: str | None = None
    sub_plan_call: SubPlanCallDef | None = None
    invoke_outcome: str | None = None

    if action_stmts:
        _, action_node = action_stmts[0]
        # Bare call/invoke (no assignment)
        if isinstance(action_node, ast.Expr) and isinstance(action_node.value, ast.Call):
            call_node = action_node.value
            call_name = _get_call_name(call_node)
            if call_name == "call":
                action, args = _extract_call_args(call_node, source)
            elif call_name == "invoke":
                action, args, sub_plan_call = _extract_invoke_args(call_node, source)
                invoke_outcome = "accepted"
        # Assigned call/invoke: var = call(...)
        elif isinstance(action_node, ast.Assign) and isinstance(action_node.value, ast.Call):
            target = action_node.targets[0]
            if not isinstance(target, ast.Name):
                raise _error("call/invoke result must be assigned to a simple variable", action_node, source)
            result_alias = target.id
            call_node = action_node.value
            call_name = _get_call_name(call_node)
            if call_name == "call":
                action, args = _extract_call_args(call_node, source)
                update[result_alias] = "$__result__"
            elif call_name == "invoke":
                action, args, sub_plan_call = _extract_invoke_args(call_node, source)
                update[result_alias] = "$__result__"
                invoke_outcome = "accepted"

    # --- Process update assignments ---
    # Delegates alias rewriting and shadowing detection to the shared helper
    # so llm_eval and for_each follow the same rules.
    update_py: dict[str, str] = {}
    _fold_update_stmts(update, update_stmts, result_alias, state_name, source, update_py=update_py)

    return TransitionDef(
        src=state_name,
        dst=dst,
        action=action,
        args=args,
        guard=guard,
        guard_py=guard_py,
        update=update,
        update_py=update_py,
        sub_plan_call=sub_plan_call,
        invoke_outcome=invoke_outcome,
    )


def _extract_goto_target(stmt: ast.stmt, source: str) -> str:
    """Extract the state name from ``goto(state_name)``."""
    assert isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
    call = stmt.value
    if not call.args or not isinstance(call.args[0], ast.Name):
        raise _error(
            "goto() argument must be a state name (bare identifier), e.g. goto(done)",
            stmt, source,
        )
    return call.args[0].id


def _extract_call_args(
    call_node: ast.Call, source: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract ``(tool_name, args)`` from ``call(tool, arg1, arg2, ...)``."""
    if not call_node.args:
        raise _error("call() requires at least one argument: the tool name", call_node, source)
    if call_node.keywords:
        kw = call_node.keywords[0]
        raise _error(
            f"call() does not accept keyword arguments (e.g. {kw.arg}=...). "
            f"Tool calls use positional arguments: call(tool_name, arg1, arg2, ...).",
            kw.value, source,
        )
    first = call_node.args[0]
    if not isinstance(first, ast.Name):
        raise _error(
            "call() first argument must be a tool name (bare identifier), "
            f"got: {ast.unparse(first)}",
            first, source,
        )
    tool_name = first.id
    args = [_parse_arg(a, source) for a in call_node.args[1:]]
    return tool_name, args


def _extract_invoke_args(
    call_node: ast.Call, source: str,
) -> tuple[str, list[dict[str, Any]], SubPlanCallDef]:
    """Extract ``(action_name, args, sub_plan_call)`` from ``invoke(plan, arg1, ...)``."""
    if not call_node.args:
        raise _error("invoke() requires at least one argument: the plan name", call_node, source)
    if call_node.keywords:
        kw = call_node.keywords[0]
        raise _error(
            f"invoke() does not accept keyword arguments (e.g. {kw.arg}=...). "
            f"Sub-plan invocations use positional arguments: invoke(plan_name, arg1, arg2, ...).",
            kw.value, source,
        )
    first = call_node.args[0]
    if not isinstance(first, ast.Name):
        raise _error(
            "invoke() first argument must be a plan name (bare identifier)",
            first, source,
        )
    plan_name = first.id
    args = [_parse_arg(a, source) for a in call_node.args[1:]]
    action_name = f"__invoke__{plan_name}"
    sub_plan_call = SubPlanCallDef(plan_name=plan_name, args=args)
    return action_name, args, sub_plan_call


# ---------------------------------------------------------------------------
# llm_eval
# ---------------------------------------------------------------------------

def _parse_llm_eval(
    source: str,
    state_name: str,
    guard: str | None,
    assign: ast.AnnAssign | ast.Assign,
    dst: str,
    type_decls: dict[str, ast.expr] | None = None,
    update_stmts: list[tuple[int, ast.stmt]] | None = None,
    guard_py: str | None = None,
) -> TransitionDef:
    """Parse ``var: type = llm_eval(...)`` or multi-output ``v1, v2 = llm_eval(...)``.

    Single output:
        var: type = llm_eval(infer(...), hint='...', ensures='...')

    Multi-output (tuple unpacking with preceding bare annotations):
        item_ids: list[str]
        product_ids: list[str]
        item_ids, product_ids = llm_eval(infer(...), hint='...', ensures='...')
    """
    if isinstance(assign, ast.AnnAssign):
        call_node = assign.value
    else:
        call_node = assign.value
    assert isinstance(call_node, ast.Call)

    # --- Extract outputs ---
    outputs: list[LLMEvalOutputDef] = []

    if isinstance(assign, ast.AnnAssign):
        # Single output: var: type = llm_eval(...)
        target = assign.target
        if not isinstance(target, ast.Name):
            raise _error(
                "llm_eval output must be a simple variable with type annotation",
                assign, source,
            )
        oname = target.id
        otype = _annotation_to_type_str(assign.annotation, source)
        outputs.append(LLMEvalOutputDef(name=oname, type=otype))
    else:
        # Multi-output: a, b = llm_eval(...)
        target = assign.targets[0]
        if not isinstance(target, ast.Tuple):
            raise _error(
                "llm_eval output must be a type-annotated variable or a tuple",
                assign, source,
            )
        decls = type_decls or {}
        for elt in target.elts:
            if not isinstance(elt, ast.Name):
                raise _error(
                    "Multi-output llm_eval targets must be simple variable names",
                    elt, source,
                )
            if elt.id not in decls:
                raise _error(
                    f"Multi-output llm_eval: output '{elt.id}' needs a preceding type annotation.\n"
                    f"Fix: declare types before the tuple unpacking, e.g.:\n"
                    f"    {elt.id}: <type>\n"
                    f"    ...",
                    elt, source,
                )
            outputs.append(LLMEvalOutputDef(
                name=elt.id,
                type=_annotation_to_type_str(decls[elt.id], source),
            ))

    # --- Extract infer args ---
    arg_names: list[str] = []
    if call_node.args:
        first_arg = call_node.args[0]
        if _is_call_to(first_arg, "infer"):
            for a in first_arg.args:
                if isinstance(a, ast.Name):
                    arg_names.append(a.id)
                else:
                    raise _error(
                        "infer() arguments must be variable names",
                        a, source,
                    )
        else:
            raise _error(
                "llm_eval() first argument must be infer(var1, var2, ...)",
                first_arg, source,
            )

    # --- Extract kwargs ---
    hint: str | None = None
    ensures: str | None = None
    ensures_py: str | None = None
    retries: int = 3
    model: str | None = None

    for kw in call_node.keywords:
        if kw.arg == "hint":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                hint = kw.value.value
            else:
                raise _error("llm_eval hint must be a string literal", kw.value, source)
        elif kw.arg == "ensures":
            # Accept either a raw Python expression (preferred) or a string literal (legacy)
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                ensures = normalize_expr_string(kw.value.value)
            else:
                ensures_py = ast.unparse(kw.value)
                ensures = _ast_to_dsl(kw.value, source)
        elif kw.arg == "retries":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int):
                retries = kw.value.value
            else:
                raise _error("llm_eval retries must be an integer literal", kw.value, source)
        elif kw.arg == "model":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                model = kw.value.value
            else:
                raise _error("llm_eval model must be a string literal", kw.value, source)

    if hint is None:
        raise _error(
            "llm_eval() missing required 'hint' keyword argument.\n"
            "Fix: add hint='description of what to compute'",
            call_node, source,
        )
    if ensures is None:
        raise _error(
            "llm_eval() missing required 'ensures' keyword argument.\n"
            "Fix: add ensures='postcondition expression as string'",
            call_node, source,
        )

    llm_eval_def = LLMEvalDef(
        outputs=outputs,
        args=arg_names,
        ensures=ensures,
        ensures_py=ensures_py,
        hint=hint,
        retries=retries,
        model=model,
    )

    # Build update map (same as existing dsl_parser)
    update: dict[str, str] = {}
    if len(outputs) == 1:
        update[outputs[0].name] = "$__result__"
    else:
        for out in outputs:
            update[out.name] = f"$__result__._f_{out.name}"

    # Fold in any post-action assignments the branch collected.  Without
    # this, updates like ``total_price = ...`` that appear after the
    # llm_eval get silently dropped and downstream reachability analysis
    # incorrectly flags them as undefined.  The output names are marked
    # protected so ``picked: str = llm_eval(...); picked = 'x'`` is
    # rejected rather than silently discarding the model's output.
    update_py: dict[str, str] = {}
    if update_stmts:
        output_names = frozenset(o.name for o in outputs)
        _fold_update_stmts(
            update, update_stmts, None, state_name, source,
            protected_names=output_names,
            update_py=update_py,
        )

    return TransitionDef(
        src=state_name,
        dst=dst,
        action="$llm_eval",
        args=[{"var": a} for a in arg_names],
        guard=guard,
        guard_py=guard_py,
        update=update,
        update_py=update_py,
        llm_eval_def=llm_eval_def,
    )


# ---------------------------------------------------------------------------
# foreach
# ---------------------------------------------------------------------------

def _parse_foreach(
    source: str,
    state_name: str,
    guard: str | None,
    result_var: str,
    call_node: ast.Call,
    dst: str,
    update_stmts: list[tuple[int, ast.stmt]] | None = None,
    guard_py: str | None = None,
) -> TransitionDef:
    """Parse ``var = for_each(elem, list_expr, when=..., do=tool(...))``."""
    # --- Positional args ---
    if len(call_node.args) < 2:
        raise _error(
            "for_each() requires at least 2 positional arguments: "
            "for_each(elem_var, list_expr, when=..., do=tool(...))",
            call_node, source,
        )
    elem_arg = call_node.args[0]
    if not isinstance(elem_arg, ast.Name):
        raise _error("for_each() first argument must be an element variable name", elem_arg, source)
    elem_var = elem_arg.id
    list_expr = _ast_to_dsl(call_node.args[1], source)

    # --- Keyword args ---
    elem_guard: str | None = None
    action: str | None = None
    action_args: list[dict[str, Any]] = []

    for kw in call_node.keywords:
        if kw.arg == "when":
            elem_guard = _ast_to_dsl(kw.value, source)
        elif kw.arg == "do":
            if not isinstance(kw.value, ast.Call):
                raise _error(
                    "for_each(do=...) must be a tool call, e.g. do=get_status(f.id)",
                    kw.value, source,
                )
            do_call = kw.value
            if isinstance(do_call.func, ast.Name):
                action = do_call.func.id
            else:
                raise _error(
                    "for_each(do=...) tool name must be a bare identifier",
                    do_call.func, source,
                )
            action_args = [_parse_arg(a, source) for a in do_call.args]

    if action is None:
        raise _error(
            "for_each() missing required 'do' keyword argument.\n"
            "Fix: add do=tool_name(args) to specify the tool to call per element",
            call_node, source,
        )

    foreach_def = ForeachDef(
        elem_var=elem_var,
        list_expr=list_expr,
        elem_guard=elem_guard,
        action=action,
        args=action_args,
        result_var=result_var,
    )

    # Fold any post-action assignments from the branch into the update dict
    # (parity with the call/invoke and llm_eval paths).  Uses result_var as
    # the shadowing alias so ``results = for_each(...); results = 5`` is
    # flagged.
    update: dict[str, str] = {}
    update_py: dict[str, str] = {}
    if update_stmts:
        _fold_update_stmts(update, update_stmts, result_var, state_name, source, update_py=update_py)

    return TransitionDef(
        src=state_name,
        dst=dst,
        action="$foreach",
        args=action_args,
        guard=guard,
        guard_py=guard_py,
        update=update,
        update_py=update_py,
        foreach_def=foreach_def,
    )


# ---------------------------------------------------------------------------
# invoke with match/case
# ---------------------------------------------------------------------------

def _parse_invoke_match(
    source: str,
    state_name: str,
    guard: str | None,
    match_node: ast.Match,
    collector: _BatchCollector | None = None,
    guard_py: str | None = None,
) -> list[TransitionDef]:
    """Parse ``match invoke(plan, args): case accepted(...): ... case halted(): ...``.

    When *collector* is provided, per-case structural errors are recorded on
    the collector (with a ``state 'X' > case <outcome>`` context label) and
    parsing continues with the remaining cases.  When omitted (e.g. when
    called from within ``_parse_branch`` for an inline ``match`` inside a
    branch), behaviour stays fail-fast.
    """
    subject = match_node.subject
    if not _is_call_to(subject, "invoke"):
        raise _error(
            "match subject must be invoke(plan_name, args)",
            subject, source,
        )
    _, args, sub_plan_call = _extract_invoke_args(subject, source)
    action_name = f"__invoke__{sub_plan_call.plan_name}"

    transitions: list[TransitionDef] = []

    def _parse_case(case: ast.match_case) -> TransitionDef:
        pattern = case.pattern
        # Expected: MatchCall(cls=Name('accepted'|'halted'), patterns=[...])
        if not isinstance(pattern, ast.MatchClass):
            raise _error(
                "invoke match cases must be 'case accepted(...)' or 'case halted()'",
                pattern, source,
            )
        if not isinstance(pattern.cls, ast.Name):
            raise _error(
                "invoke match case class must be 'accepted' or 'halted'",
                pattern.cls, source,
            )
        outcome = pattern.cls.id
        if outcome not in ("accepted", "halted"):
            raise _error(
                f"Unknown invoke outcome '{outcome}'. Use 'accepted' or 'halted'.",
                pattern.cls, source,
            )

        # Extract output bindings from pattern
        output_bindings: list[str] = []
        if outcome == "accepted":
            for p in pattern.patterns:
                if isinstance(p, ast.MatchAs) and p.name:
                    output_bindings.append(p.name)
                elif isinstance(p, ast.MatchMapping):
                    raise _error("Use positional patterns: case accepted(var1, var2)", p, source)
                else:
                    raise _error(
                        "Each accepted() pattern must be a variable name",
                        p, source,
                    )

        # Parse case body for updates and goto.
        # Rules (mirror _parse_branch):
        #   - at most one goto()
        #   - goto() must be the last statement
        #   - only updates + goto allowed
        update: dict[str, str] = {}
        update_py: dict[str, str] = {}
        dst: str | None = None
        goto_idx: int = -1
        for i, stmt in enumerate(case.body):
            if isinstance(stmt, ast.Expr) and _is_call_to(stmt.value, "goto"):
                if dst is not None:
                    raise _error(
                        f"Multiple goto() in '{outcome}' case of invoke at state '{state_name}'. "
                        f"Each case may have at most one goto(), as its last statement.",
                        stmt, source,
                    )
                dst = _extract_goto_target(stmt, source)
                goto_idx = i
            elif isinstance(stmt, ast.Assign):
                target = stmt.targets[0]
                if not isinstance(target, ast.Name):
                    raise _error("Assignment target must be a simple variable", stmt, source)
                update[target.id] = _ast_to_dsl(stmt.value, source)
                update_py[target.id] = ast.unparse(stmt.value)
            else:
                raise _error(
                    f"Only variable updates and goto() are allowed in invoke "
                    f"'{outcome}' branches.",
                    stmt, source,
                )

        if dst is not None and goto_idx != len(case.body) - 1:
            raise _error(
                f"goto() must be the last statement in the '{outcome}' case of "
                f"invoke at state '{state_name}'. "
                f"Move goto() to the end; remove any statements after it.",
                case.body[goto_idx + 1], source,
            )

        if dst is None:
            raise _error(
                f"'{outcome}' branch in invoke at state '{state_name}' is missing a goto().",
                case, source,
            )

        return TransitionDef(
            src=state_name,
            dst=dst,
            action=action_name,
            args=args,
            guard=guard,
            guard_py=guard_py,
            update=update,
            update_py=update_py,
            sub_plan_call=sub_plan_call,
            invoke_outcome=outcome,
            invoke_output_bindings=output_bindings if outcome == "accepted" else None,
        )

    for idx, case in enumerate(match_node.cases):
        # Derive a case label for the batch context.  Fall back to index when
        # we can't statically name the outcome (e.g. malformed pattern).
        case_label = f"case #{idx + 1}"
        if (isinstance(case.pattern, ast.MatchClass)
                and isinstance(case.pattern.cls, ast.Name)):
            case_label = f"case {case.pattern.cls.id}"

        if collector is None:
            transitions.append(_parse_case(case))
        else:
            try:
                transitions.append(_parse_case(case))
            except ValueError as exc:
                collector.record(
                    f"state '{state_name}' > {case_label}", exc,
                )

    if not transitions and collector is None:
        raise _error(
            "invoke match block has no cases. Add 'case accepted(...)' and/or 'case halted()'.",
            match_node, source,
        )

    return transitions


# ---------------------------------------------------------------------------
# State body parsing
# ---------------------------------------------------------------------------

def _parse_state_body(
    source: str,
    state_name: str,
    stmts: list[ast.stmt],
    collector: _BatchCollector | None = None,
) -> list[TransitionDef]:
    """Parse a @state function body into TransitionDef(s).

    When *collector* is provided, per-branch / per-case errors are recorded
    instead of aborting so sibling branches can still be parsed.  Structural
    violations that apply to the whole state body (statements before/after
    an if/match, empty body) continue to propagate — those are single-site
    and batching them wouldn't reveal additional context.
    """
    if not stmts:
        raise ValueError(f"State '{state_name}' has an empty body.")

    transitions: list[TransitionDef] = []

    # Find the structural construct (if/match) if any, and any preceding statements
    struct_idx: int | None = None
    for i, s in enumerate(stmts):
        if isinstance(s, (ast.If, ast.Match)):
            struct_idx = i
            break

    if struct_idx is not None:
        struct_node = stmts[struct_idx]
        prefix_stmts = stmts[:struct_idx]
        suffix_stmts = stmts[struct_idx + 1:]

        # Reject statements after the if/match
        if suffix_stmts:
            raise _error(
                f"In state '{state_name}': no statements are allowed after "
                f"if/elif/else or match. Move all logic inside the branches.",
                suffix_stmts[0], source,
            )

        # Reject assignments before if/match with clear guidance
        if prefix_stmts:
            prefix_lines = "\n".join(
                f"  Line {s.lineno}: {ast.unparse(s)}" for s in prefix_stmts
            )
            kind = "if/elif/else" if isinstance(struct_node, ast.If) else "match"
            raise _error(
                f"In state '{state_name}': statements before {kind} are not allowed. "
                f"Each transition's updates are tied to a specific branch.\n\n"
                f"Found before {kind}:\n{prefix_lines}\n\n"
                f"Fix: move these assignments to a preceding state that goto()s to '{state_name}', "
                f"or put them inside the branch where they're needed.",
                prefix_stmts[0], source,
            )

        # Parse the structural construct
        if isinstance(struct_node, ast.If):
            _collect_if_branches(source, state_name, struct_node, transitions, collector)
        else:
            transitions.extend(
                _parse_invoke_match(source, state_name, None, struct_node, collector)
            )
    else:
        # Unconditional — all statements form one branch.
        # Collector forwarded so an inline ``match invoke(...)`` body
        # records per-case errors rather than collapsing to one.
        if collector is None:
            result = _parse_branch(source, state_name, None, stmts)
            if isinstance(result, list):
                transitions.extend(result)
            else:
                transitions.append(result)
        else:
            try:
                result = _parse_branch(source, state_name, None, stmts, collector)
            except ValueError as exc:
                collector.record(f"state '{state_name}'", exc)
            else:
                if isinstance(result, list):
                    transitions.extend(result)
                else:
                    transitions.append(result)

    return transitions


def _collect_if_branches(
    source: str,
    state_name: str,
    if_node: ast.If,
    transitions: list[TransitionDef],
    collector: _BatchCollector | None = None,
) -> None:
    """Recursively collect branches from an if/elif/else chain.

    When *collector* is provided, a structural error in one branch is
    recorded (with a ``state 'X' > branch 'if ...'`` context label) and
    parsing continues with sibling arms so the planner sees every broken
    branch in a single retry round.
    """

    def _run(guard: str | None, body: list[ast.stmt], label: str, guard_py: str | None = None) -> None:
        # Collector forwarded so per-case errors from an inline
        # ``match invoke(...)`` inside this branch are recorded
        # individually rather than collapsed to "branch failed".
        if collector is None:
            result = _parse_branch(source, state_name, guard, body, guard_py=guard_py)
        else:
            try:
                result = _parse_branch(source, state_name, guard, body, collector, guard_py=guard_py)
            except ValueError as exc:
                collector.record(f"state '{state_name}' > {label}", exc)
                return
        if isinstance(result, list):
            transitions.extend(result)
        else:
            transitions.append(result)

    # if branch
    guard_text = _ast_to_dsl(if_node.test, source)
    guard_py_text = ast.unparse(if_node.test)
    _run(guard_text, if_node.body, f"branch 'if {guard_text}'", guard_py=guard_py_text)

    # elif / else
    if if_node.orelse:
        if len(if_node.orelse) == 1 and isinstance(if_node.orelse[0], ast.If):
            # elif chain
            _collect_if_branches(source, state_name, if_node.orelse[0], transitions, collector)
        else:
            # else branch
            _run("otherwise", if_node.orelse, "branch 'else'")


# ---------------------------------------------------------------------------
# Plan function parsing
# ---------------------------------------------------------------------------

def _parse_plan_function(
    source: str,
    func: ast.FunctionDef,
    collector: _BatchCollector | None = None,
) -> PlanDef:
    """Parse a top-level ``def plan_name(...):`` into a PlanDef.

    When *collector* is provided, per-state and per-body-statement errors are
    recorded (with a ``plan 'X' > state 'Y' ...`` context label) and parsing
    continues so the resulting PlanDef aggregates every valid state the
    author managed to write.  Callers are expected to invoke
    :meth:`_BatchCollector.raise_if_any` once parsing finishes.
    """
    name = func.name
    variables: dict[str, str] = {}
    initial_ctx: dict[str, Any] = {}
    input_names: list[str] = []
    requires_list: list[str] = []
    ensures_list: list[str] = []
    accepting: list[str] = []
    halting: list[str] = []
    transitions: list[TransitionDef] = []
    state_order: list[str] = []
    uses: list[str] = []
    outputs: dict[str, str] = {}
    state_descriptions: dict[str, str] = {}

    def _register_state(label: str) -> None:
        if label not in state_order:
            state_order.append(label)

    # --- Function parameters (sub-plan inputs, type-only) ---
    for arg in func.args.args:
        vname = arg.arg
        if arg.annotation:
            vtype = _annotation_to_type_str(arg.annotation, source)
        else:
            raise _error(
                f"Parameter '{vname}' must have a type annotation, e.g. {vname}: str",
                arg, source,
            )
        variables[vname] = vtype
        input_names.append(vname)

    # --- Return annotation → outputs ---
    if func.returns:
        ret = func.returns
        # Expect Outputs(name=type, ...)
        if isinstance(ret, ast.Call) and isinstance(ret.func, ast.Name) and ret.func.id == "Outputs":
            for kw in ret.keywords:
                oname = kw.arg
                otype = _annotation_to_type_str(kw.value, source)
                outputs[oname] = otype
                variables[oname] = otype
        else:
            raise _error(
                "Return annotation must be Outputs(name=type, ...), e.g. "
                "-> Outputs(refund_amount=int)",
                ret, source,
            )

    # --- Walk function body ---
    def _handle_stmt(stmt: ast.stmt) -> None:
        # Skip docstrings (string literal expressions) — they're valid Python
        # but don't affect plan semantics.
        if (isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)):
            return

        # Annotated assignment: var: type = value (inputs)
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            vname = stmt.target.id
            if vname in outputs:
                raise _error(
                    f"'{vname}' is declared as both an output (in Outputs(...)) "
                    f"and a top-level variable. Output variables cannot have "
                    f"initial values — they must be assigned inside a state.",
                    stmt, source,
                )
            vtype = _annotation_to_type_str(stmt.annotation, source)
            variables[vname] = vtype
            input_names.append(vname)
            if stmt.value is not None:
                initial_ctx[vname] = _ast_to_dsl(stmt.value, source)

        # Expression statement: requires(), ensures(), uses(), accepting(), halting()
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            fname = _get_call_name(call)
            if fname == "requires":
                for arg in call.args:
                    requires_list.append(_ast_to_dsl(arg, source))
            elif fname == "ensures":
                for arg in call.args:
                    ensures_list.append(_ast_to_dsl(arg, source))
            elif fname == "uses":
                for arg in call.args:
                    if isinstance(arg, ast.Name):
                        uses.append(arg.id)
                    else:
                        raise _error("uses() arguments must be plan names (bare identifiers)", arg, source)
            elif fname == "accepting":
                for arg in call.args:
                    if isinstance(arg, ast.Name):
                        accepting.append(arg.id)
                        _register_state(arg.id)
                    else:
                        raise _error("accepting() argument must be a state name", arg, source)
            elif fname == "halting":
                for arg in call.args:
                    if isinstance(arg, ast.Name):
                        halting.append(arg.id)
                        _register_state(arg.id)
                    else:
                        raise _error("halting() argument must be a state name", arg, source)
            else:
                raise _error(
                    f"Unknown top-level call '{fname}()'. "
                    f"Expected: requires(), ensures(), uses(), accepting(), halting(), "
                    f"or a @state function.",
                    stmt, source,
                )

        # @state decorated function
        elif isinstance(stmt, ast.FunctionDef) and any(
            isinstance(d, ast.Name) and d.id == "state" for d in stmt.decorator_list
        ):
            sname = stmt.name
            _register_state(sname)
            if stmt.args.args:
                raise _error(
                    f"State function '{sname}' must not have parameters. "
                    f"States access plan variables directly.",
                    stmt, source,
                )
            # Extract docstring (if any) before parsing the body.
            docstring = ast.get_docstring(stmt)
            if docstring:
                state_descriptions[sname] = docstring
            body = stmt.body
            if docstring:
                body = [s for s in body
                        if not (isinstance(s, ast.Expr)
                                and isinstance(s.value, ast.Constant)
                                and isinstance(s.value.value, str))]
            if collector is None:
                try:
                    for tdef in _parse_state_body(source, sname, body):
                        _register_state(tdef.dst)
                        transitions.append(tdef)
                except ValueError as exc:
                    raise ValueError(f"In state '{sname}': {exc}") from exc
            else:
                try:
                    collected_tdefs = _parse_state_body(source, sname, body, collector)
                except ValueError as exc:
                    collector.record(f"state '{sname}'", exc)
                    return
                for tdef in collected_tdefs:
                    _register_state(tdef.dst)
                    transitions.append(tdef)

        # Pass statement (allowed at top level for empty plans)
        elif isinstance(stmt, ast.Pass):
            return

        else:
            raise _error(
                "Unexpected statement in plan body. Expected: variable declarations (type annotation required), "
                "requires(), ensures(), uses(), @state functions, accepting(), halting().",
                stmt, source,
            )

    # Push a plan-name prefix onto the collector for the duration of this
    # function's body so every nested ``record(...)`` call — state-level,
    # branch-level, case-level — inherits the plan qualifier automatically.
    if collector is None:
        for stmt in func.body:
            _handle_stmt(stmt)
    else:
        with collector.scope(f"plan '{name}' > "):
            for stmt in func.body:
                try:
                    _handle_stmt(stmt)
                except ValueError as exc:
                    # Escaped from _handle_stmt (e.g. param/return annotation
                    # checks that fire outside the body loop, or unknown
                    # top-level constructs).  Label with just the scoped
                    # prefix — no further qualifier.
                    collector.record("", exc)

    initial_state = state_order[0] if state_order else ""

    if state_order and not accepting:
        import warnings
        warnings.warn(
            f"Plan '{name}' has no accepting() declaration. "
            f"The plan can never successfully complete.",
            stacklevel=2,
        )

    return PlanDef(
        name=name,
        states=state_order,
        initial_state=initial_state,
        accepting=accepting,
        halting=halting,
        variables=variables,
        transitions=transitions,
        initial_ctx=initial_ctx,
        input_names=input_names,
        requires=requires_list,
        ensures=ensures_list,
        uses=uses,
        outputs=outputs,
        source=source,
        state_descriptions=state_descriptions,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_plans_py(source: str) -> dict[str, PlanDef]:
    """Parse Python source containing plan definitions into PlanDef objects.

    Each top-level ``def`` in the source is treated as a plan definition.
    Returns a dict mapping plan names to their :class:`PlanDef`.

    Parameters
    ----------
    source : str
        Python source code containing one or more plan functions.

    Raises
    ------
    ValueError
        On syntax errors, structural violations, or unsupported constructs.
    SyntaxError
        If the source is not valid Python.
    """
    if not source.strip():
        return {}

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise SyntaxError(
            f"Plan source is not valid Python: {exc.msg}\n"
            f"Line {exc.lineno}: {exc.text}"
        ) from exc

    plans: dict[str, PlanDef] = {}
    collector = _BatchCollector()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            try:
                pdef = _parse_plan_function(source, node, collector)
            except ValueError as exc:
                collector.record(f"plan '{node.name}'", exc)
                continue
            if pdef.name in plans:
                collector.record(
                    f"plan '{pdef.name}'",
                    ValueError(f"Duplicate plan name: '{pdef.name}'"),
                )
                continue
            plans[pdef.name] = pdef
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue  # silently skip imports
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # skip module docstrings
        else:
            collector.record(
                "top level",
                _error(
                    "Only function definitions (plans) are allowed at the top level.",
                    node, source,
                ),
            )

    collector.raise_if_any()
    # Defensive: ``raise_if_any`` is expected to raise whenever errors
    # were recorded.  If a future caller swaps in a non-raising variant
    # (e.g. a "soft parse" mode), refuse to hand back half-built plans
    # — ``_handle_stmt`` returns early on per-branch errors and the
    # containing PlanDef may be missing transitions.
    if collector.errors:  # pragma: no cover — defensive
        raise ValueError(
            f"parse_plans_py: {len(collector.errors)} error(s) recorded "
            "but raise_if_any() did not raise; refusing to return a "
            "partially-built plan dict."
        )
    return plans

