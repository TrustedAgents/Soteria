"""Z3 ExprRef → Dafny expression-string translation.

Walks Z3 AST nodes (produced by ``z3_types.py``, ``expr_parser.py``,
``compile.py``) and emits syntactically valid Dafny expressions.

The translation dispatches on:
  - ``expr.decl().kind()`` for Z3 built-in operators
  - ``expr.decl().name()`` for Soteria-specific UFs/operations
  - ``z3.is_quantifier(expr)`` for ForAll / Exists
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import z3

from soteria.verify.dafny.types import z3_sort_to_dafny, DeclTracker, _sanitize_dafny_id
from soteria.utils.z3_types import (
    is_list_sort, list_elem_sort,
    is_dict_sort, dict_key_sort, dict_val_sort,
    _map_registry,
)


@dataclass
class ExprContext:
    """State carried through expression translation."""
    decls: DeclTracker
    helpers_needed: set[str] = field(default_factory=set)
    _var_names: dict[int, str] = field(default_factory=dict)


def z3_expr_to_dafny(expr: z3.ExprRef, ctx: ExprContext) -> str:
    """Translate a Z3 expression into a Dafny expression string."""

    # --- Literals ---
    if z3.is_int_value(expr):
        return str(expr.as_long())
    if z3.is_rational_value(expr):
        r = expr.as_fraction()
        return f"({r.numerator}.0 / {r.denominator}.0)"
    if z3.is_true(expr):
        return "true"
    if z3.is_false(expr):
        return "false"
    if z3.is_string_value(expr):
        s = expr.as_string()
        escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'

    # --- Quantifiers ---
    if z3.is_quantifier(expr):
        return _translate_quantifier(expr, ctx)

    # --- Variables (uninterpreted constants) ---
    # Nullary datatype constructors (e.g., Optional.none()) are also
    # is_const with arity 0, so check the decl kind first.
    if z3.is_const(expr) and expr.decl().arity() == 0:
        if expr.decl().kind() == z3.Z3_OP_DT_CONSTRUCTOR:
            return _translate_constructor(expr, [], ctx)
        name = expr.decl().name()
        if isinstance(name, str) and not name.startswith("__"):
            return _sanitize_dafny_id(name)

    # --- Application nodes ---
    if z3.is_app(expr):
        return _translate_app(expr, ctx)

    return f"/* UNSUPPORTED: {expr} */"


# ---------------------------------------------------------------------------
# Application nodes — dispatch by Z3 decl kind and decl name
# ---------------------------------------------------------------------------

def _translate_app(expr: z3.ExprRef, ctx: ExprContext) -> str:
    decl = expr.decl()
    kind = decl.kind()
    name = decl.name()
    n = expr.num_args()
    args = [expr.arg(i) for i in range(n)]

    # --- Arithmetic ---
    if kind == z3.Z3_OP_ADD:
        return _infix("+", args, ctx)
    if kind == z3.Z3_OP_SUB:
        if n == 1:
            return f"(-({_e(args[0], ctx)}))"
        return _infix("-", args, ctx)
    if kind == z3.Z3_OP_MUL:
        return _infix("*", args, ctx)
    if kind == z3.Z3_OP_DIV or kind == z3.Z3_OP_IDIV:
        return _infix("/", args, ctx)
    if kind == z3.Z3_OP_MOD:
        return _infix("%", args, ctx)
    if kind == z3.Z3_OP_UMINUS:
        return f"(-({_e(args[0], ctx)}))"

    # --- Boolean logic ---
    if kind == z3.Z3_OP_AND:
        return _infix("&&", args, ctx)
    if kind == z3.Z3_OP_OR:
        return _infix("||", args, ctx)
    if kind == z3.Z3_OP_NOT:
        return f"(!({_e(args[0], ctx)}))"
    if kind == z3.Z3_OP_IMPLIES:
        return f"({_e(args[0], ctx)} ==> {_e(args[1], ctx)})"
    if kind == z3.Z3_OP_TRUE:
        return "true"
    if kind == z3.Z3_OP_FALSE:
        return "false"

    # --- Comparison ---
    if kind == z3.Z3_OP_EQ:
        return f"({_e(args[0], ctx)} == {_e(args[1], ctx)})"
    if kind == z3.Z3_OP_DISTINCT:
        return _pairwise_neq(args, ctx)
    if kind == z3.Z3_OP_LE:
        return f"({_e(args[0], ctx)} <= {_e(args[1], ctx)})"
    if kind == z3.Z3_OP_LT:
        return f"({_e(args[0], ctx)} < {_e(args[1], ctx)})"
    if kind == z3.Z3_OP_GE:
        return f"({_e(args[0], ctx)} >= {_e(args[1], ctx)})"
    if kind == z3.Z3_OP_GT:
        return f"({_e(args[0], ctx)} > {_e(args[1], ctx)})"

    # --- ITE ---
    if kind == z3.Z3_OP_ITE:
        return f"(if {_e(args[0], ctx)} then {_e(args[1], ctx)} else {_e(args[2], ctx)})"

    # --- String operations ---
    if kind == z3.Z3_OP_SEQ_LENGTH:
        return f"|{_e(args[0], ctx)}|"
    if kind == z3.Z3_OP_SEQ_CONCAT:
        return _infix("+", args, ctx)
    if kind == z3.Z3_OP_SEQ_AT:
        return f"{_e(args[0], ctx)}[{_e(args[1], ctx)}]"
    if kind == z3.Z3_OP_SEQ_EXTRACT:
        return f"{_e(args[0], ctx)}[{_e(args[1], ctx)}..{_e(args[1], ctx)} + {_e(args[2], ctx)}]"
    if kind == z3.Z3_OP_SEQ_CONTAINS:
        # Dafny: substring containment as a method or existential
        s = _e(args[0], ctx)
        sub = _e(args[1], ctx)
        return f"SeqContains({s}, {sub})"
    if kind == z3.Z3_OP_SEQ_PREFIX:
        s = _e(args[1], ctx)
        pre = _e(args[0], ctx)
        return f"SeqIsPrefix({pre}, {s})"
    if kind == z3.Z3_OP_SEQ_SUFFIX:
        s = _e(args[1], ctx)
        suf = _e(args[0], ctx)
        return f"SeqIsSuffix({suf}, {s})"
    if kind == z3.Z3_OP_SEQ_UNIT:
        return f"[{_e(args[0], ctx)}]"
    if kind == z3.Z3_OP_SEQ_NTH:
        return f"{_e(args[0], ctx)}[{_e(args[1], ctx)}]"

    # --- Numeric / string conversions ---
    if kind == z3.Z3_OP_TO_REAL:
        return f"({_e(args[0], ctx)} as real)"
    if kind == z3.Z3_OP_TO_INT:
        return f"({_e(args[0], ctx)} as int)"
    if kind == z3.Z3_OP_IS_INT:
        return f"({_e(args[0], ctx)} == ({_e(args[0], ctx)} as int) as real)"
    if kind == z3.Z3_OP_STR_TO_INT:
        ctx.helpers_needed.add("StringToInt")
        return f"StringToInt({_e(args[0], ctx)})"
    if kind == z3.Z3_OP_INT_TO_STR:
        ctx.helpers_needed.add("IntToString")
        return f"IntToString({_e(args[0], ctx)})"

    # --- Array operations (used inside ListArr / DictMap internals) ---
    if kind == z3.Z3_OP_SELECT:
        return _translate_select(expr, args, ctx)
    if kind == z3.Z3_OP_STORE:
        return _translate_store(expr, args, ctx)

    # --- Datatype operations ---
    if kind == z3.Z3_OP_DT_CONSTRUCTOR:
        return _translate_constructor(expr, args, ctx)
    if kind == z3.Z3_OP_DT_ACCESSOR:
        return _translate_accessor(expr, args, ctx)
    if kind == z3.Z3_OP_DT_RECOGNISER:
        return _translate_recognizer(expr, args, ctx)
    if kind == z3.Z3_OP_DT_IS:
        return _translate_recognizer(expr, args, ctx)

    # --- Soteria-specific UFs by name ---
    if isinstance(name, str):
        # ListArr operations
        if name == "list_len":
            return f"|{_e(args[0], ctx)}|"
        if name == "list_elems":
            return _e(args[0], ctx)

        # seq_map / seq_mapi UFs
        if name.startswith("__map_") or name.startswith("__mapi_"):
            return _translate_map_uf(name, args, ctx)

        # fold / foldi RecFunctions
        if name.startswith("fold_") or name.startswith("foldi_"):
            return _translate_fold(name, args, ctx)

        # count RecFunctions
        if name.startswith("count_"):
            return _translate_count(name, args, ctx)

        # seq_indexof UF
        if name == "seq_indexof":
            return _translate_indexof(args, ctx)

        # String lexicographic ordering — Z3 emits str.<=, str.< but
        # Dafny's built-in <=, < on seq<char> is the prefix relation,
        # not lexicographic.  Use prelude helpers instead.
        if name == "str.<=":
            return f"StringLe({_e(args[0], ctx)}, {_e(args[1], ctx)})"
        if name == "str.<":
            return f"StringLt({_e(args[0], ctx)}, {_e(args[1], ctx)})"

        # dict accessors
        if name == "dict_vals" or name == "dict_keys":
            return _e(args[0], ctx)

    # --- Uninterpreted constants/functions ---
    if n == 0:
        return _sanitize_dafny_id(name)
    if n > 0:
        translated_args = ", ".join(_e(a, ctx) for a in args)
        return f"{_sanitize_dafny_id(name)}({translated_args})"

    return f"/* UNSUPPORTED: {expr} */"


# ---------------------------------------------------------------------------
# Array Select/Store — context-dependent on whether this is ListArr or DictMap
# ---------------------------------------------------------------------------

def _translate_select(expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    array_expr = args[0]
    index = args[1]

    # Check if the Select is reading from a ListArr's list_elems accessor
    if _is_list_elems_access(array_expr):
        list_expr = array_expr.arg(0)
        return f"{_e(list_expr, ctx)}[{_e(index, ctx)}]"

    # Check if reading from a DictMap's dict_vals accessor → d[k]
    if _is_dict_vals_access(array_expr):
        dict_expr = array_expr.arg(0)
        return f"{_e(dict_expr, ctx)}[{_e(index, ctx)}]"

    # Check if reading from a DictMap's dict_keys accessor → k in d
    if _is_dict_keys_access(array_expr):
        dict_expr = array_expr.arg(0)
        return f"({_e(index, ctx)} in {_e(dict_expr, ctx)})"

    # Generic array select (Lambda application)
    return f"{_e(array_expr, ctx)}[{_e(index, ctx)}]"


def _translate_store(expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    return f"{_e(args[0], ctx)}[{_e(args[1], ctx)} := {_e(args[2], ctx)}]"


def _is_list_elems_access(expr: z3.ExprRef) -> bool:
    return (z3.is_app(expr)
            and expr.decl().name() == "list_elems"
            and is_list_sort(expr.arg(0).sort()))


def _is_dict_vals_access(expr: z3.ExprRef) -> bool:
    return (z3.is_app(expr)
            and expr.decl().name() == "dict_vals"
            and is_dict_sort(expr.arg(0).sort()))


def _is_dict_keys_access(expr: z3.ExprRef) -> bool:
    return (z3.is_app(expr)
            and expr.decl().name() == "dict_keys"
            and is_dict_sort(expr.arg(0).sort()))


# ---------------------------------------------------------------------------
# Datatype constructors / accessors / recognizers
# ---------------------------------------------------------------------------

def _translate_constructor(expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    sort = expr.sort()
    decl = expr.decl()
    ctor_name = decl.name()

    # Ensure the type is declared
    z3_sort_to_dafny(sort, ctx.decls)

    sort_name = sort.name()
    # ListArr constructors — translate to seq literal or operations
    if is_list_sort(sort):
        return _translate_list_constructor(expr, args, ctx)
    # DictMap constructors
    if is_dict_sort(sort):
        return _translate_dict_constructor(expr, args, ctx)

    # Map Z3 constructor names to Dafny constructor names for known types
    dfy_ctor = _z3_ctor_to_dafny(ctor_name, sort_name)

    # Regular datatype: Type.ctor(args)
    if len(args) == 0:
        return f"{sort_name}.{dfy_ctor}"
    translated = ", ".join(_e(a, ctx) for a in args)
    return f"{sort_name}.{dfy_ctor}({translated})"


def _translate_list_constructor(
    expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext
) -> str:
    """Handle mk_list(elems_array, length).

    Patterns:
    - append: mk_list(Store(elems, len, v), len + 1)
    - set: mk_list(Store(elems, i, v), len)
    - concat: mk_list(Lambda(...), len1 + len2)
    - reverse: mk_list(Lambda(reverse_pattern), len)
    """
    if len(args) != 2:
        return f"/* UNSUPPORTED list ctor: {expr} */"

    elems_arg = args[0]
    len_arg = args[1]

    # Identity: mk_list(list_elems(x), list_len(x)) → x
    if (_is_list_elems_access(elems_arg)
            and z3.is_app(len_arg) and len_arg.decl().name() == "list_len"
            and len_arg.num_args() == 1
            and elems_arg.arg(0).eq(len_arg.arg(0))):
        return _e(elems_arg.arg(0), ctx)

    # Store pattern → append or set
    if z3.is_app(elems_arg) and elems_arg.decl().kind() == z3.Z3_OP_STORE:
        return _translate_list_store(elems_arg, len_arg, ctx)

    # Lambda pattern → concat or reverse
    if z3.is_quantifier(elems_arg) and elems_arg.num_vars() == 1:
        concat = _try_translate_concat(elems_arg, len_arg, ctx)
        if concat is not None:
            return concat

    # Fall back to opaque representation
    ctx.helpers_needed.add("SeqFromArray")
    return f"SeqFromArray({_e(elems_arg, ctx)}, {_e(len_arg, ctx)})"


def _try_translate_concat(
    lambda_expr: z3.ExprRef,
    len_arg: z3.ExprRef,
    ctx: ExprContext,
) -> str | None:
    """Detect list_concat pattern and translate to ``a + b``.

    Pattern: Lambda([i], If(i < list_len(a), list_elems(a)[i], list_elems(b)[i - list_len(a)]))
    with length = list_len(a) + list_len(b).
    """
    body = lambda_expr.body()
    if not (z3.is_app(body) and body.decl().kind() == z3.Z3_OP_ITE):
        return None
    cond = body.arg(0)
    then_branch = body.arg(1)
    else_branch = body.arg(2)

    # cond: Var(0) < list_len(a)
    if not (z3.is_app(cond) and cond.decl().kind() == z3.Z3_OP_LT):
        return None
    if not z3.is_var(cond.arg(0)):
        return None
    len_a_expr = cond.arg(1)
    if not (z3.is_app(len_a_expr) and len_a_expr.decl().name() == "list_len"):
        return None
    list_a = len_a_expr.arg(0)

    # then: Select(list_elems(a), Var(0))
    if not (z3.is_app(then_branch) and then_branch.decl().kind() == z3.Z3_OP_SELECT):
        return None
    then_arr = then_branch.arg(0)
    if not (z3.is_app(then_arr) and then_arr.decl().name() == "list_elems"
            and then_arr.arg(0).eq(list_a)):
        return None

    # else: Select(list_elems(b), Var(0) - list_len(a))
    if not (z3.is_app(else_branch) and else_branch.decl().kind() == z3.Z3_OP_SELECT):
        return None
    else_arr = else_branch.arg(0)
    if not (z3.is_app(else_arr) and else_arr.decl().name() == "list_elems"):
        return None
    list_b = else_arr.arg(0)

    return f"({_e(list_a, ctx)} + {_e(list_b, ctx)})"


def _translate_list_store(
    store_expr: z3.ExprRef, len_expr: z3.ExprRef, ctx: ExprContext
) -> str:
    """Translate mk_list(Store(elems, idx, val), new_len).

    If the Store index equals the old length and new_len = old_len + 1 → append.
    Otherwise → seq update (set at index).
    """
    base_array = store_expr.arg(0)
    idx = store_expr.arg(1)
    val = store_expr.arg(2)

    # Check if base is a list_elems accessor to recover the source list
    if _is_list_elems_access(base_array):
        src_list = base_array.arg(0)
        src_list_dfy = _e(src_list, ctx)
        idx_dfy = _e(idx, ctx)
        val_dfy = _e(val, ctx)

        # Distinguish append vs set by checking the length expression.
        # Append: mk_list(Store(list_elems(s), list_len(s), v), list_len(s)+1)
        # Set:    mk_list(Store(list_elems(s), i, v), list_len(s))
        if _is_append_pattern(idx, len_expr, src_list):
            return f"({src_list_dfy} + [{val_dfy}])"
        return f"{src_list_dfy}[{idx_dfy} := {val_dfy}]"

    # Chain of Stores on a constant array → concrete seq literal [v0, v1, ...]
    elements = _unpack_store_chain(store_expr)
    if elements is not None:
        elems_dfy = ", ".join(_e(v, ctx) for _, v in sorted(elements))
        return f"[{elems_dfy}]"

    val_dfy = _e(val, ctx)
    idx_dfy = _e(idx, ctx)
    return f"/* list_store fallback */ [{val_dfy}]"


def _is_append_pattern(
    idx: z3.ExprRef, len_expr: z3.ExprRef, src_list: z3.ExprRef,
) -> bool:
    """Check if Store index == list_len(src) and new len == list_len(src) + 1.

    This distinguishes append (add element at end) from set (update at index).
    List concatenation uses a Lambda encoding and is handled separately.
    """
    if not (z3.is_app(idx) and idx.decl().name() == "list_len"
            and idx.num_args() == 1 and idx.arg(0).eq(src_list)):
        return False
    if z3.is_app(len_expr) and len_expr.decl().kind() == z3.Z3_OP_ADD:
        for i in range(len_expr.num_args()):
            arg = len_expr.arg(i)
            if z3.is_int_value(arg) and arg.as_long() == 1:
                other = len_expr.arg(1 - i) if len_expr.num_args() == 2 else None
                if (other is not None and z3.is_app(other)
                        and other.decl().name() == "list_len"
                        and other.arg(0).eq(src_list)):
                    return True
    return False


def _unpack_store_chain(
    expr: z3.ExprRef,
) -> list[tuple[int, z3.ExprRef]] | None:
    """Unpack Store(Store(...K(sort, default)..., i0, v0), iN, vN) into [(i, v), ...]."""
    elements: list[tuple[int, z3.ExprRef]] = []
    current = expr
    while z3.is_app(current) and current.decl().kind() == z3.Z3_OP_STORE:
        idx = current.arg(1)
        val = current.arg(2)
        if not z3.is_int_value(idx):
            return None
        elements.append((idx.as_long(), val))
        current = current.arg(0)
    if z3.is_app(current):
        if current.decl().kind() == z3.Z3_OP_CONST_ARRAY:
            return elements
        # FreshConst array (e.g. from make_seq) is also a valid base
        if z3.is_const(current) and current.decl().arity() == 0:
            return elements
    return None


def _translate_dict_constructor(
    expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext
) -> str:
    """Handle mk_dict(vals_array, keys_array)."""
    if len(args) != 2:
        return f"/* UNSUPPORTED dict ctor: {expr} */"

    vals_arg = args[0]
    keys_arg = args[1]

    # dict_put pattern: mk_dict(Store(vals, k, v), Store(keys, k, true))
    if (z3.is_app(vals_arg) and vals_arg.decl().kind() == z3.Z3_OP_STORE
            and z3.is_app(keys_arg) and keys_arg.decl().kind() == z3.Z3_OP_STORE):
        key_expr = vals_arg.arg(1)
        val_expr = vals_arg.arg(2)
        base_vals = vals_arg.arg(0)
        base_keys = keys_arg.arg(0)

        # Try to recover the source dict
        if _is_dict_vals_access(base_vals) and _is_dict_keys_access(base_keys):
            src_dict = base_vals.arg(0)
            return f"{_e(src_dict, ctx)}[{_e(key_expr, ctx)} := {_e(val_expr, ctx)}]"

    # dict_remove pattern: mk_dict(vals, Store(keys, k, false))
    if (z3.is_app(keys_arg) and keys_arg.decl().kind() == z3.Z3_OP_STORE):
        key_expr = keys_arg.arg(1)
        key_val = keys_arg.arg(2)
        if z3.is_false(key_val):
            base_keys = keys_arg.arg(0)
            if _is_dict_keys_access(base_keys):
                src_dict = base_keys.arg(0)
                k_sort = z3_sort_to_dafny(key_expr.sort(), ctx.decls)
                k_dfy = _e(key_expr, ctx)
                src_dfy = _e(src_dict, ctx)
                return (f"(map k': {k_sort} | k' in {src_dfy} && k' != {k_dfy} "
                        f":: {src_dfy}[k'])")

    return f"map[] /* dict ctor fallback */"


def _translate_accessor(expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    acc_name = expr.decl().name()
    obj = args[0]

    # ListArr accessors are handled at the Select level
    if acc_name == "list_elems" or acc_name == "list_len":
        if acc_name == "list_len":
            return f"|{_e(obj, ctx)}|"
        return _e(obj, ctx)

    # DictMap accessors are handled at the Select level
    if acc_name in ("dict_vals", "dict_keys"):
        return _e(obj, ctx)

    # Optional "value" accessor
    obj_sort = obj.sort()
    sort_name = obj_sort.name() if isinstance(obj_sort, z3.DatatypeSortRef) else ""
    if sort_name.startswith("Optional_") and acc_name == "value":
        return f"{_e(obj, ctx)}.value"

    # Union2/Union3 accessors — field names match in types.py
    # (left_value, right_value, mid_value)

    # Regular datatype field access
    field_name = _dafny_accessor_name(acc_name, sort_name)
    return f"{_e(obj, ctx)}.{field_name}"


def _z3_ctor_to_dafny(z3_ctor_name: str, sort_name: str) -> str:
    """Map Z3 constructor names to Dafny constructor names.

    Optional: none → None_{sort}, some → Some_{sort}
    Union2: left → Left, right → Right
    Union3: left → Left, mid → Mid, right → Right
    """
    if sort_name.startswith("Optional_"):
        if z3_ctor_name == "none":
            return f"None_{sort_name}"
        if z3_ctor_name == "some":
            return f"Some_{sort_name}"
    if sort_name.startswith("Union2_"):
        if z3_ctor_name == "left":
            return "Left"
        if z3_ctor_name == "right":
            return "Right"
    if sort_name.startswith("Union3_"):
        if z3_ctor_name == "left":
            return "Left"
        if z3_ctor_name == "mid":
            return "Mid"
        if z3_ctor_name == "right":
            return "Right"
    return z3_ctor_name


def _dafny_accessor_name(z3_name: str, type_name: str) -> str:
    """Map Z3 accessor name back to Dafny field name."""
    # Reverse the _{TypeName}_name → n_name mapping
    prefix = f"_{type_name}_name"
    if z3_name == prefix:
        return "n_name"
    return _sanitize_dafny_id(z3_name)


def _translate_recognizer(expr: z3.ExprRef, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    """Translate ``is(ctor, expr)`` → ``expr.ctor?``."""
    decl = expr.decl()
    rec_name = decl.name()
    obj = args[0]

    ctor_name = None
    # DT_IS: extract constructor name from sexpr pattern (_ is <ctor>)
    if rec_name == "is":
        import re
        m = re.search(r'\(_ is (\w+)\)', expr.sexpr())
        if m:
            ctor_name = m.group(1)
    # DT_RECOGNISER: name follows "is(ctor_name)" or "is_ctor" pattern
    if ctor_name is None:
        if rec_name.startswith("is(") and rec_name.endswith(")"):
            ctor_name = rec_name[3:-1]
        elif rec_name.startswith("is_"):
            ctor_name = rec_name[3:]
        else:
            ctor_name = rec_name

    # Map Z3 constructor names to Dafny names for Optional/Union types
    obj_sort = obj.sort()
    sort_name = obj_sort.name() if isinstance(obj_sort, z3.DatatypeSortRef) else ""
    dfy_ctor = _z3_ctor_to_dafny(ctor_name, sort_name)

    return f"{_e(obj, ctx)}.{dfy_ctor}?"


# ---------------------------------------------------------------------------
# Quantifiers
# ---------------------------------------------------------------------------

def _translate_quantifier(expr: z3.ExprRef, ctx: ExprContext) -> str:
    is_forall = expr.is_forall()
    num_vars = expr.num_vars()
    body = expr.body()

    bindings = []
    # substitute_vars expects substitutions in reverse de Bruijn order:
    # index 0 (innermost) → last positional arg
    subs = []
    for i in range(num_vars):
        vname = expr.var_name(i)
        vsort = expr.var_sort(i)
        dfy_sort = z3_sort_to_dafny(vsort, ctx.decls)
        bindings.append(f"{_sanitize_dafny_id(vname)}: {dfy_sort}")
        subs.append(z3.Const(vname, vsort))

    subst_body = z3.substitute_vars(body, *subs)

    # Try to unroll: ForAll(i, 0 <= i < |concrete_list| ==> P(list[i]))
    # into P(list[0]) && P(list[1]) && ... — avoids nested index
    # well-formedness issues in Dafny ensures clauses.
    if num_vars == 1:
        unrolled = _try_unroll_concrete_quantifier(subst_body, subs[0], is_forall, ctx)
        if unrolled is not None:
            return unrolled

    body_dfy = z3_expr_to_dafny(subst_body, ctx)
    binds = ", ".join(bindings)
    q = "forall" if is_forall else "exists"
    return f"({q} {binds} :: {body_dfy})"


def _try_unroll_concrete_quantifier(
    body: z3.ExprRef,
    var: z3.ExprRef,
    is_forall: bool,
    ctx: ExprContext,
) -> str | None:
    """Unroll a quantifier bounded by a concrete list into a flat conjunction/disjunction.

    Matches:  Implies(And(var >= 0, var < list_len(L)), P)
    where L is a concrete sequence literal (from make_seq).
    """
    if not z3.is_implies(body):
        return None
    guard = body.arg(0)
    inner = body.arg(1)

    concrete_len = _extract_concrete_list_bound(guard, var)
    if concrete_len is None or concrete_len > 16:
        return None

    # Find the concrete list expression used in the bound
    list_expr = _extract_list_from_bound(guard, var)
    if list_expr is None:
        return None
    elements = _try_extract_list_elements(list_expr)
    if elements is None or len(elements) != concrete_len:
        return None

    parts = []
    for elem in elements:
        instantiated = z3.simplify(z3.substitute(inner, (var, elem)))
        parts.append(z3_expr_to_dafny(instantiated, ctx))

    op = " && " if is_forall else " || "
    joined = op.join(f"({p})" for p in parts)
    return f"({joined})"


def _extract_concrete_list_bound(
    guard: z3.ExprRef, var: z3.ExprRef,
) -> int | None:
    """If guard is And(var >= 0, var < list_len(L)) where L has concrete length, return that length."""
    if not z3.is_and(guard):
        return None
    for i in range(guard.num_args()):
        arg = guard.arg(i)
        if not (z3.is_app(arg) and arg.decl().kind() in (z3.Z3_OP_LT, z3.Z3_OP_LE)):
            continue
        lhs, rhs = arg.arg(0), arg.arg(1)
        # var < list_len(L)
        if z3.is_app(rhs) and rhs.decl().name() == "list_len":
            if str(lhs) == str(var):
                len_arg = rhs.arg(0)
                if z3.is_app(len_arg) and len_arg.num_args() == 2:
                    len_val = len_arg.arg(1)
                    if z3.is_int_value(len_val):
                        return len_val.as_long()
        # list_len(L) > var
        if z3.is_app(lhs) and lhs.decl().name() == "list_len":
            if str(rhs) == str(var):
                len_arg = lhs.arg(0)
                if z3.is_app(len_arg) and len_arg.num_args() == 2:
                    len_val = len_arg.arg(1)
                    if z3.is_int_value(len_val):
                        return len_val.as_long()
    return None


def _extract_list_from_bound(
    guard: z3.ExprRef, var: z3.ExprRef,
) -> z3.ExprRef | None:
    """Extract the list expression L from a bound guard containing list_len(L)."""
    if not z3.is_and(guard):
        return None
    for i in range(guard.num_args()):
        arg = guard.arg(i)
        if not z3.is_app(arg):
            continue
        for j in range(arg.num_args()):
            sub = arg.arg(j)
            if z3.is_app(sub) and sub.decl().name() == "list_len":
                return sub.arg(0)
    return None


def _try_extract_list_elements(
    list_expr: z3.ExprRef,
) -> list[z3.ExprRef] | None:
    """Extract concrete elements from a ListArr constructed via make_seq."""
    if not (z3.is_app(list_expr) and list_expr.num_args() == 2):
        return None
    elems_array = list_expr.arg(0)
    len_val = list_expr.arg(1)
    if not z3.is_int_value(len_val):
        return None
    n = len_val.as_long()
    chain = _unpack_store_chain(elems_array)
    if chain is None:
        return None
    idx_map = {idx: val for idx, val in chain}
    if not all(i in idx_map for i in range(n)):
        return None
    return [idx_map[i] for i in range(n)]


# ---------------------------------------------------------------------------
# HOF translations
# ---------------------------------------------------------------------------

def _translate_map_uf(name: str, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    """Translate __map_N(s) or __mapi_N(s) → Dafny sequence comprehension."""
    src_list = args[0]
    src_dfy = _e(src_list, ctx)

    registry_entry = _map_registry.get(name)
    if registry_entry is None:
        return f"/* unknown map UF: {name} */ {src_dfy}"

    lam, is_mapi = registry_entry
    elem_sort = list_elem_sort(src_list.sort())
    elem_dfy = z3_sort_to_dafny(elem_sort, ctx.decls)

    if is_mapi:
        return (f"seq(|{src_dfy}|, (i_: int) requires 0 <= i_ < |{src_dfy}| => "
                f"{_translate_lambda_body(lam, ['i_', f'{src_dfy}[i_]'], ctx)})")
    else:
        return (f"seq(|{src_dfy}|, (i_: int) requires 0 <= i_ < |{src_dfy}| => "
                f"{_translate_lambda_body(lam, [f'{src_dfy}[i_]'], ctx)})")


def _translate_fold(name: str, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    """Translate fold_T_U(lam, init, elems, len) → SeqFoldLeft(f, init, s)."""
    is_foldi = name.startswith("foldi_")
    # args: lam, init, elems_array, length
    # But we want to pass the list, not the raw array
    lam = args[0]
    init = args[1]
    # For fold, we reconstruct: the elems array and length form a list conceptually
    # SeqFoldLeft helper from prelude
    helper = "SeqFoldLefti" if is_foldi else "SeqFoldLeft"
    ctx.helpers_needed.add(helper)

    init_dfy = _e(init, ctx)
    # args[2] is list_elems(s), args[3] is list_len(s).
    # Recover the source list variable (already seq<T> in Dafny).
    list_dfy = _recover_list_var(args[2], args[3], ctx)
    if list_dfy is None:
        list_dfy = _e(args[2], ctx)

    lam_dfy = _translate_lambda_as_fn(lam, is_foldi, ctx)
    return f"{helper}({lam_dfy}, {init_dfy}, {list_dfy})"


def _translate_count(name: str, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    """Translate count_T(lam, elems, len) → SeqCount(p, s).

    The Z3 count RecFunction operates on ``(lam, list_elems(s), list_len(s))``.
    In Dafny, list variables are already ``seq<T>``, so we reconstruct the
    original variable from the accessor calls.
    """
    ctx.helpers_needed.add("SeqCount")
    lam = args[0]
    lam_dfy = _translate_lambda_as_fn(lam, False, ctx)

    elems_expr = args[1]
    len_expr = args[2]
    # Try to recover the original list variable from list_elems/list_len
    seq_dfy = _recover_list_var(elems_expr, len_expr, ctx)
    if seq_dfy is not None:
        return f"SeqCount({lam_dfy}, {seq_dfy})"

    elems_dfy = _e(elems_expr, ctx)
    len_dfy = _e(len_expr, ctx)
    return f"SeqCount({lam_dfy}, {elems_dfy}[..{len_dfy}])"


def _recover_list_var(
    elems_expr: z3.ExprRef,
    len_expr: z3.ExprRef,
    ctx: 'ExprContext',
) -> str | None:
    """If elems and len are list_elems(s) and list_len(s), return Dafny name for s."""
    if not (z3.is_app(elems_expr) and z3.is_app(len_expr)):
        return None
    e_name = elems_expr.decl().name()
    l_name = len_expr.decl().name()
    if not (e_name == "list_elems" and l_name == "list_len"):
        return None
    if elems_expr.num_args() != 1 or len_expr.num_args() != 1:
        return None
    e_arg = elems_expr.arg(0)
    l_arg = len_expr.arg(0)
    if e_arg.eq(l_arg):
        return _e(e_arg, ctx)
    return None


def _translate_indexof(args: list[z3.ExprRef], ctx: ExprContext) -> str:
    """Translate seq_indexof(s, elem, offset) → SeqIndexOf(s, elem, offset)."""
    ctx.helpers_needed.add("SeqIndexOf")
    s_dfy = _e(args[0], ctx)
    elem_dfy = _e(args[1], ctx)
    offset_dfy = _e(args[2], ctx)
    return f"SeqIndexOf({s_dfy}, {elem_dfy}, {offset_dfy})"


def _translate_lambda_body(lam: z3.ExprRef, arg_names: list[str], ctx: ExprContext) -> str:
    """Translate a Z3 Lambda body, substituting bound vars with given names.

    The lambda is an Array-typed expression (Z3 Lambda). We need to
    extract the body and substitute the bound variables.
    """
    if z3.is_quantifier(lam):
        # Lambda is stored as a quantifier (Z3 Lambda → forall internally)
        num_vars = lam.num_vars()
        body = lam.body()
        subs = []
        for i in range(num_vars):
            vsort = lam.var_sort(i)
            if i < len(arg_names):
                subs.append(z3.Const(arg_names[num_vars - 1 - i], vsort))
            else:
                subs.append(z3.Const(f"arg{i}", vsort))
        subst_body = z3.substitute_vars(body, *subs)
        return z3_expr_to_dafny(subst_body, ctx)

    # Not a quantifier — opaque lambda reference
    return f"/* opaque lambda */ {arg_names[0] if arg_names else '?'}"


def _translate_lambda_as_fn(lam: z3.ExprRef, is_indexed: bool, ctx: ExprContext) -> str:
    """Translate a Z3 Lambda into a Dafny anonymous function expression."""
    if z3.is_quantifier(lam):
        num_vars = lam.num_vars()
        body = lam.body()
        params = []
        subs = []
        for i in range(num_vars):
            vname = f"p{i}"
            vsort = lam.var_sort(i)
            dfy_sort = z3_sort_to_dafny(vsort, ctx.decls)
            params.append(f"{vname}: {dfy_sort}")
            subs.append(z3.Const(vname, vsort))

        subs.reverse()
        subst_body = z3.substitute_vars(body, *subs)
        body_dfy = z3_expr_to_dafny(subst_body, ctx)
        params_str = ", ".join(params)
        return f"({params_str}) => {body_dfy}"

    return "/* opaque fn */"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _e(expr: z3.ExprRef, ctx: ExprContext) -> str:
    """Shorthand for recursive translation."""
    return z3_expr_to_dafny(expr, ctx)


def _infix(op: str, args: list[z3.ExprRef], ctx: ExprContext) -> str:
    parts = [_e(a, ctx) for a in args]
    return f"({f' {op} '.join(parts)})"


def _pairwise_neq(args: list[z3.ExprRef], ctx: ExprContext) -> str:
    if len(args) == 2:
        return f"({_e(args[0], ctx)} != {_e(args[1], ctx)})"
    pairs = []
    for i in range(len(args)):
        for j in range(i + 1, len(args)):
            pairs.append(f"({_e(args[i], ctx)} != {_e(args[j], ctx)})")
    return f"({' && '.join(pairs)})"
