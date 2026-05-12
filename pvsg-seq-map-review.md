# Review: seq_map/seq_mapi — UF Axioms → Direct Lambda Construction

## Summary of Change

Replaces the axiomatized uninterpreted function (UF) encoding for `seq_map`/`seq_mapi` with direct Z3 Lambda construction. Previously, each map produced a unique `__map_N(s)` UF with axioms for length preservation and element-wise correspondence. Now, the result is a `mk_list(Lambda(i, body), len(s))` — a ListArr whose backing array is a Lambda expression. The solver reasons about it natively via `Select(Lambda(...), j)` simplification.

This eliminates: the `_map_registry` (global mutable state), `_map_counter`, `_map_protected`, `protect_map_registry()` / `reset_map_registry()` (now no-ops), and the special-case `__map_`/`__mapi_` handler in `eval_z3`. The Dafny backend translates the Lambda-backed ListArr as a `seq(n, (i_) => body)` comprehension — no longer needs to look up the registry.

**Risk assessment: LOW.** The change is a simplification. The new encoding is strictly more transparent to Z3 (Lambda is native, not axiomatized). All 188 existing tests pass. The Dafny translation produces correct output. Runtime evaluation works via `z3.simplify` which natively reduces `Select(Lambda(...), concrete_index)`.

---

## Correctness Analysis

### Z3 Static Verification

**Before:** `seq_map(lam, s)` → `__map_N(s)` (uninterpreted) + axioms:
- `list_len(__map_N(s)) == list_len(s)`
- `ForAll i, 0 <= i < len(s) => __map_N(s)[i] == lam(s[i])`

The solver reasons via axiom instantiation (quantifier triggers).

**After:** `seq_map(lam, s)` → `mk_list(Lambda(i, lam(s[i])), list_len(s))`

The solver sees:
- `list_len(result) == list_len(s)` — direct from the `mk_list` constructor (second arg is `list_len(s)`)
- `list_get(result, j) == Select(Lambda(i, lam(s[i])), j) == lam(s[j])` — native Lambda reduction

Both properties are **definitional** rather than axiomatic, which means the solver doesn't need quantifier instantiation to reason about them. This is strictly stronger for decidability.

**Verified:** The test `test_seq_map_len_preservation` proves `list_len(mapped) == list_len(s)` without any axioms (solver returns `unsat` on the negation). The test `test_seq_map_element_access` proves `mapped[i] == s[i] + 1` without axioms.

### Runtime Evaluation

**Before:** `eval_z3` recognized `__map_N` prefix, looked up the lambda in `_map_registry`, and computed the map in Python.

**After:** `eval_z3` calls `z3.simplify(expr)` which natively reduces `Select(Lambda(i, body), concrete_j)` to `body[i/concrete_j]`. The result is a standard `mk_list(ConstArray, concrete_len)` which `from_z3` handles.

**Verified:** `test_seq_map_concrete_eval_z3` passes: `eval_z3(map(x->x+1, [10,20,30]))` returns `[11,21,31]`. Fold-over-map composition `fold(+, 0, map(x->x+1, [10,20,30]))` returns `63`.

### Dafny Translation

**Before:** `_translate_map_uf` recognized `__map_N` / `__mapi_N` UFs and emitted `seq(|s|, (i_) => body)` by looking up the lambda in `_map_registry`.

**After:** `_translate_list_constructor` recognizes that the `elems_arg` is a Lambda (quantifier with 1 var) and emits `seq(len, (i_: sort) requires 0 <= i_ < len => body)` directly.

**Verified:** `test_map_int_increment` confirms `list_map(x -> x+1, nums)` produces `seq(|nums|, (i_: int) requires 0 <= i_ < |nums| => (1 + nums[i_]))`.

---

## Potential Issues

### I1. The Dafny Lambda translation uses hardcoded variable name `i_`

`expressions.py:344`:
```python
var_name = "i_"
```

If two nested Lambda-backed lists appear in the same Dafny expression, both use `i_` as the bound variable. Dafny scopes `seq(...)` comprehensions lexically, so nested comprehensions shadow correctly:

```dafny
seq(|a|, (i_: int) requires ... => 
  seq(|b|, (i_: int) requires ... => ...))
```

In Dafny, the inner `i_` shadows the outer `i_` within its scope — this is valid. But if the body of the outer comprehension references both `i_` (outer) and a nested seq's `i_` (inner), the shadowing would cause the outer reference to be captured by the inner scope.

**Risk:** Low for current plans — nested maps are rare. But if a plan has `seq_map(x -> seq_map(y -> x + y, inner), outer)`, the Dafny translation would shadow `i_` and potentially produce wrong results.

**Mitigation:** Use `z3.FreshInt` to generate unique names, matching the Z3 side which already uses `mi!0`, `mi!1`, etc. The current code hardcodes `i_` but Z3's Lambda uses `mi!N` — the translation substitutes the Z3 de Bruijn variable with `i_`.

### I2. `z3.simplify` on Lambda body may lose structure needed for Dafny

`expressions.py:343`:
```python
body = z3.simplify(elems_arg.body())
```

`z3.simplify` on the Lambda body could rewrite it in ways that the Dafny translator doesn't handle. For example, if the body contains `ite(cond, a, b)`, `simplify` might hoist or merge conditions. The Dafny translator has handlers for `ite` etc., but simplification could produce unexpected AST shapes.

**Risk:** Low — `simplify` on simple arithmetic and field projections produces standard forms. But complex bodies (conditional maps, nested selects) could be affected.

**Mitigation:** Test with representative airline plan expressions. The existing test `test_map_field_projection` covers field access. A test with a conditional body (`x -> if x > 0 then x else -x`) would add coverage.

### I3. `protect_map_registry` / `reset_map_registry` are no-ops but callers have stale comments

Multiple call sites still have comments explaining *why* they call these functions:
- `airline_setup.py:39`: "they survive reset_map_registry() between planner retries / tasks"
- `run_experiments.py:748`: "so they survive reset_map_registry() calls between planner retries"
- `agent.py:1671`: `reset_map_registry()` — still called but does nothing

**Risk:** None (the functions are no-ops). But the stale comments and unnecessary calls add confusion. Consider removing the calls and comments in a follow-up cleanup.

### I4. `_map_registry_lookup` referenced from `z3_eval.py` is removed

The old `eval_z3` imported `_map_registry_lookup` from `z3_types`. The import is removed in the diff (the `__map_` handler is deleted). If any other code still imports `_map_registry_lookup`, it will crash.

**Verified:** No remaining references outside the deleted code. The `_map_registry` dict and `_map_registry_lookup` function are both gone from `z3_types.py`, and no imports exist elsewhere.

### I5. `reset_solver` keeps `reset_maps` parameter but ignores it

`z3_types.py:36`:
```python
def reset_solver(*, reset_maps: bool = True) -> None:
```

The parameter is still in the signature but the body no longer uses it (the `if reset_maps: reset_map_registry()` call was removed). `agent.py:1917` calls `reset_solver(reset_maps=False)` — this doesn't crash (the keyword is accepted) but the parameter is dead code.

**Risk:** None (no crash). But the dead parameter and `agent.py:1917`'s `reset_maps=False` suggest the caller expects behavior that no longer exists. Clean up: remove the parameter from the signature, and remove `reset_maps=False` from the caller.

### I6. The `compile.py` re-export changes `list_map_expr` → `list_map`

`compile.py:45`:
```python
_get_list_uf, list_map, list_mapi,
```

Previously exported `list_map_expr, list_mapi_expr`. Any external code importing from `compile.py` with the old names will get `ImportError`.

**Verified:** Only `expr_parser.py` imports these, and it was updated. No external code found importing the old names.

---

## Summary

| Item | Type | Risk |
|------|------|------|
| I1 — Hardcoded `i_` in nested Lambdas | Edge case | **Low** — nested maps are rare; Dafny scoping handles single-level correctly |
| I2 — `z3.simplify` on Lambda body | Edge case | **Low** — standard forms work; complex bodies untested |
| I3 — Stale comments/calls to no-op functions | Cleanup | **None** — harmless |
| I4 — `_map_registry_lookup` removal | Breaking change | **None** — no remaining callers |
| I5 — `reset_solver(reset_maps=)` dead parameter | Dead code | **None** — parameter accepted but ignored; `agent.py:1917` passes it |
| I6 — `list_map_expr` → `list_map` rename | Breaking change | **None** — only internal caller updated |

The change is clean. It eliminates ~160 lines of mutable global state (the map registry, counter, protected set) and the special-case `eval_z3` handler, replacing them with ~20 lines of direct Lambda construction. The Dafny translation handles the new representation correctly. All tests pass.

The one item worth verifying: **I5** — `reset_solver(reset_maps=False)` callers, if any exist.
