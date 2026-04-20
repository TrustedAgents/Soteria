from .language import (HappensBefore, ValueFlows, QCall, QVar, And, Or, Not, Implies, Spec,
                       ForAll, Exists, call, var, happens_before, formula, value_flows, input_of, output_of,
                       has_happened, is_accepting_state, is_terminating_state, at_state)
from .verifier import Verifier, verify_plan
from .progress import structurally_reach, guard_feasible, precondition_feasible, ensures_hold
from .trace import TraceStep, extract_trace, check_trace, check_all_specs as check_all_trace_specs, serialize_trace
from .dafny import VerificationBackend, verify_plan_dafny, emit_dafny  # noqa: F401

# Z3 helpers for writing specs — re-exported from z3_types (which has no
# soteria dependencies, so no circular import risk).
from soteria.utils.z3_types import (  # noqa: F401
    # List
    list_len, list_get, list_head, list_last, list_elems, list_elem_sort,
    list_append, list_concat, list_set, list_reverse,
    list_distinct, list_subset,
    is_list_sort, list_sort,
    # Dict
    dict_get, has_key, dict_put, dict_remove, dict_get_or, dict_keys_subset,
    is_dict_sort, dict_sort, dict_key_sort, dict_val_sort,
)


def proj(expr, field_name: str):
    """Project a named field from a Z3 DatatypeSort expression.

    Shorthand for accessing named fields in specs without manually
    iterating over constructor accessors.

    Example::

        proj(user, "membership") == z3.StringVal("gold")
    """
    import z3
    sort = expr.sort()
    # 'name' fields are renamed to '_{TypeName}_name' in Z3 encoding
    # to avoid collision with DatatypeSortRef.name(). Try both.
    candidates = [field_name]
    if field_name == "name":
        candidates.append(f"_{sort.name()}_name")
    for i in range(sort.constructor(0).arity()):
        acc = sort.accessor(0, i)
        if acc.name() in candidates:
            return acc(expr)
    raise ValueError(f"Field {field_name!r} not found in sort {sort.name()}")