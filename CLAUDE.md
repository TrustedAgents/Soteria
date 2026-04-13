# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Soteria — Plan-Guarded Agentic Systems

Soteria is a framework for building **formally verified agentic systems**. An LLM agent is guided by a **plan** (a finite-state machine with guards and contracts), and its actions are verified against **specifications** using Z3 SMT solving.

## Commands

```bash
# Install (Python 3.11+ required)
pip install -e .
pip install -e ".[dev]"     # includes pytest

# Run all tests
python -m pytest tests/ -v

# Run a single test file
python -m pytest tests/test_list_dict_encoding.py -v

# Run a single test by name
python -m pytest tests/test_plan_verification.py::test_guard_feasible -v

# Verify a plan file (from benchmarks/tau2-bench/)
cd benchmarks/tau2-bench
python verify_plan.py plans/airline/modify_flight.plan --setup airline_setup
python verify_plan.py plans/airline/modify_flight.plan --no-setup   # well-formedness only
python verify_plan.py plans/airline/modify_flight.plan --setup airline_setup -v  # verbose

# Benchmark setup (first time only)
git submodule update --init --recursive
pip install -e benchmarks/dependencies/tau2-bench
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data

# Run benchmark experiments (from benchmarks/tau2-bench/)
python run_experiments.py --domain airline --model openai/gpt-4o --execute
python run_experiments.py --domain airline --model openai/gpt-4o --verify_only
python run_experiments.py --domain airline --model openai/gpt-4o --execute --replay plans/airline/plans.json
```

## Architecture Overview

```
Task  -->  Decomposer (api/decomposer.py)  -->  Blueprint
               |                                     |
               v                                     v
          Planner (api/planner.py)  <-- enriched task + blueprint
               |
               v
          Plan DSL  -->  compile (utils/)  -->  verify (verify/)
               |                                     |
               v                                     v
User/LLM  -->  AgentLoop (system.py)  -->  Plan FSM (plan/)
                    |                          |
                    v                          v
              Tool Execution            Verification (verify/)
              (eval_action)             (progress, specs, pgraph)
                    |                          |
                    v                          v
              State Updates             Z3 Solver
              (eval_z3)                 (guards, contracts, axioms)
```

## Core Modules

### `src/soteria/system.py` — Runtime Engine
The Plan-Guarded Agentic System (PGAS). Implements transition rules 1-7 (Rule 7 = TimeTravel Rewind):
- **Rule 1 (Step)**: LLM generates text, no tool call
- **Rule 2 (Invoke)**: LLM requests tool call, finds enabled transition via guard check
- **Rule 3 (Call)**: Tool executed, postcondition checked, state updated via `_apply_update`
- **Rule 4 (Drop)**: Tool call suppressed at accepting state
- **Rule 5 (Continue)**: Empty queue at non-accepting state
- **Rule 6 (Auto-fire)**: `llm_eval` and `foreach` transitions fire automatically when their guard is satisfied (Phase 0 in `step()`)

Key runtime functions:
- `_apply_update()`: uses `eval_z3()` (not `from_z3()`) to evaluate update expressions that may contain list higher-order operations.
- `_execute_foreach()`: iterates list elements, calls tool per element, collects results with per-element provenance tracking.
- `_execute_llm_eval()`: prompts LLM via DSPy, checks ensures postcondition with diagnostic feedback on failure.
- `_check_llm_eval_ensures()`: substitutes all plan variables (including outer scope via `sigma`), returns `(bool, diagnostic_str)`.
- `_serialize_val()`: JSON serialization for LLM prompts (uses `model_dump_json()` for Pydantic models).

### `src/soteria/plan/` — Plan Data Structures
- **`plan.py`**: `Plan` dataclass — states, transitions, contracts, path conditions, value summaries, axioms. Key methods: `analyze()`, `compute_path_conditions()`, `populate_value_summaries()`.
- **`transition.py`**: `Transition`, `Var`, `ActionContract`, `AbsState`, `ConcreteState`, `LLMEvalSpec`, `ForeachSpec`. `resolve_args()` evaluates Z3 expressions directly (not via string round-trip) to avoid Z3 `str()` representation issues.

### `src/soteria/utils/` — Compiler, Z3 Encoding, Parsing

The utils package is split into focused modules:

**`z3_types.py`** — Z3 type encodings (no soteria dependencies):
- Solver wrapper: `SolverWrapper`, `get_solver`, `reset_solver`
- List encoding: `ListArr_T { mk_list(list_elems: Array(Int, T), list_len: Int) }`
  - Helpers: `list_sort()`, `is_list_sort()`, `list_elem_sort()`, `list_elems()`, `list_len()`, `list_get()`, `list_append()`, `list_concat()`, `list_set()`, `list_head()`, `list_last()`, `list_reverse()`, `list_distinct()`, `list_subset()`
- Dict encoding: `DictMap_K_V { mk_dict(dict_vals: Array(K,V), dict_keys: Array(K,Bool)) }`
  - Helpers: `dict_sort()`, `is_dict_sort()`, `dict_get()`, `dict_put()`, `has_key()`, `dict_remove()`, `dict_get_or()`, `dict_keys_subset()`
- List HOF operations (three tiers):
  1. **Fully defined** (native Array semantics): `list_map_expr`, `list_mapi_expr` — `mk_list(Lambda([i], f(elems[i])), len)`
  2. **Axiomatized RecFunctions**: `list_fold_uf`, `list_foldi_uf`, `list_count_uf` — recursive Z3 definitions
  3. **Axiomatized UF**: `list_indexof_uf` — UF with first-occurrence specification axiom
- All axiomatized UFs return `(expr, axioms: list[BoolRef])`

**`z3_eval.py`** — Z3↔Python conversion and runtime evaluation:
- `type_to_str`: Python type → DSL type string
- `to_z3` / `from_z3`: Python value ↔ Z3 expression conversion
- `eval_z3`: Runtime evaluator extending `from_z3` with concrete UF evaluation. Recursively walks AST via `_contains_eval_uf()` to handle nested UFs.
- `solve_for_value`, `check_tauto`: Solver-based helpers
- `make_value_for`: Construct Python data model instances from Z3 values
- `eval_expr`: Evaluate a DSL expression string in a concrete state

**`registry.py`** — Tool and plan registries:
- `ToolRegistry`: Maps action names to callables, manages typing context
- `PlanRegistry`: Registers verified sub-plans, derives contracts
- `type_str_to_sort`: DSL type string → Z3 sort conversion
- `tool_def_from_callable`: Creates ToolDef from Python callables
- `derive_plan_contract`: Derive ActionContract from a compiled sub-plan

**`dsl_parser.py`** — Plan DSL text parsing:
- `parse_plan` / `parse_plans`: Parse plan source text into `PlanDef` structures
- `compile_plans`: Topologically sort and compile multiple plan definitions
- Internal parsers: `_parse_state_block`, `_parse_transition_body`, `_parse_invoke_block`, `_parse_llm_eval_block`, `_parse_foreach_block`, `_parse_call_line`
- `_find_matching_brace`: Tracks `'`/`"` quoted strings and **skips `hint` lines entirely** (they may contain unescaped apostrophes like `user's` that would break quote tracking)

**`compile.py`** — Plan compiler and re-export hub:
- `compile_plan()`: Iterative type-context propagation compiler. Parses DSL strings for guards, updates, ensures, pre/post conditions via `_parse()` which wraps `parse_expr_with_axioms()` to collect UF axioms.
- Re-exports all public symbols from the modules above for backward compatibility. Existing `from soteria.utils.compile import X` statements continue to work.

**`expr_parser.py`** — DSL Expression Parser:
- Parses plan DSL expressions into Z3 ASTs. Grammar: `expr → or → and → not → cmp → add → mul → postfix → atom`.
- `seq_*` builtins dispatch to list operations (ListArr) or native Z3 Seq ops (strings) based on argument sort via `_is_z3_seq()`.
- `parse_expr_with_axioms()` returns `(expr, axioms)` — axioms from axiomatized UFs.
- `parse_expr()` backward-compatible wrapper that discards axioms.
- Dict builtins: `has_key`, `dict_get_or`, `dict_remove`, `dict_keys_subset`.
- List builtins: `seq_head`, `seq_last`, `seq_set`, `seq_reverse`, `seq_distinct`, `seq_subset`.
- Counting builtins: `count_at_most(pred, list, n)`, `count_at_least(pred, list, n)`, `count_equals(pred, list, n)` — expand to `NOT Exists(n+1 distinct ...)`, `Exists(n distinct ...)`, or both. Bound `n` must be a concrete integer.

**`data_model_transformer.py`** — Python→Z3 Type Mapping:
- Converts Python types (including Pydantic/dataclass models) to Z3 sorts.

### `src/soteria/verify/` — Verification Pipeline
- **`progress.py`**: Well-formedness checks — `guard_feasible()`, `precondition_feasible()`, `ensures_hold()`. Each creates a Z3 Solver, asserts `plan.axioms`, and checks conditions.
- **`verifier.py`**: Spec checker entry point. Creates `ProvGraph`, checks specs.
- **`language/pgraph.py`**: Provenance graph for dataflow analysis. Solver and Fixedpoint for reachability/flow queries. Asserts `plan.axioms` at construction. Flow axioms include `FlowPath-Chain` for composing `FlowPath` segments. `CallNode.action_name` uses the inner tool name for foreach transitions. `_free_vars` filters Z3-internal names (containing `!`).
- **`language/core.py`**: Spec DSL nodes — `ForAll`, `Exists`, `And`, `Or`, `Implies`, `HappensBefore`, `ValueFlows`, `Constraint`. `Constraint._resolve` auto-lifts foreach outputs: when `output_of(c)` resolves to a ListArr from a foreach call, wraps the predicate with an existential quantifier over list elements.
- **`language/sorts.py`**: Z3 sorts for provenance graph nodes (SNode, CNode, Variable).
- **`correctness.py`**: Spec helper functions.
- **`trace.py`**: Runtime trace validation against specs. `extract_trace` includes `Rule.LLM_EVAL` events (not just CALL/POST_FAIL) so provenance chains through llm_eval boundaries are visible. `serialize_trace` preserves `provenance` and `input_vars` fields. `_value_derived_from` checks dict keys and one level of nesting.
- **`__init__.py`**: Re-exports Z3 helpers for specs. Includes `proj(expr, field_name)` for field access in spec predicates.

### `src/soteria/api/` — Agent API
- **`agent.py`**: `AgentLoop` — orchestrates LLM interaction, plan execution, and verification. `_verify_plan()` runs the full verification pipeline: structural reachability, guard feasibility, precondition feasibility, ensures, and spec compliance. Supports optional `Decomposer` (enabled via `use_decomposer=True`) that produces a `Blueprint` before planning. **TimeTravel** (`enable_time_travel=True`): two-tier runtime recovery for under-specified plans — Tier 1 rewinds to an earlier state (with WRITE caching), Tier 2 escalates to incremental re-planning. See design decision #21.
- **`planner.py`**: LLM-based plan generation.
- **`executor.py`**: Plan execution engine.
- **`decomposer.py`**: Task Decomposer — breaks a task into sub-goals (`SubGoal`) with `strategy="reuse"` (invoke sub-plan) or `"fresh"` (planner writes new logic). Produces a `Blueprint` that the Planner receives as structured guidance. Sub-goals can reference multiple sub-plans via `sub_plan_names: list[str]`.

## Key Design Decisions

1. **Lists and dicts use Z3 Datatypes wrapping native Arrays** (not Z3 Sequences). This gives efficient O(1) Select/Store operations via Z3's Array theory decision procedure.

2. **`seq_map` is fully defined** via Lambda over the backing Array. The solver natively proves `list_get(map(f,s), i) == f(list_get(s, i))` by construction — no axioms needed.

3. **`seq_fold_left`, `seq_count` use RecFunction** — recursive Z3 definitions that the solver can unfold. `seq_indexof` uses an uninterpreted function with a first-occurrence specification axiom (quantified).

4. **`eval_z3` is the runtime evaluator**, used in `_apply_update()` and `eval_expr()`. It handles nested UFs by recursively walking the AST (`_contains_eval_uf`), evaluating children to concrete values, and rebuilding expressions.

5. **`seq_*` operations are overloaded** — they dispatch to ListArr operations or native Z3 Seq operations depending on whether the argument is a list or a string. Check `_is_z3_seq()` in the parser.

6. **Axioms are collected during compilation** via `parse_expr_with_axioms()` and stored on `Plan.axioms`. All verification solvers assert these axioms.

7. **`compute_path_conditions` uses structural convergence** for DAG states (no solver calls) and falls back to `check_tauto` only for states involved in cycles. This avoids expensive solver-based equivalence checks that dominated compilation time with the Datatype-based encoding.

8. **`llm_eval` blocks support variable updates** after the `ensures` clause. References to llm_eval output names in update RHS are rewritten to `$__result__` (single output) or `$__result__._f_<name>` (multi-output).

9. **Provenance graph `FlowPath-Chain` rule** — `FlowPath(x, z) :- FlowPath(x, y), FlowPath(y, z)` enables composing flow segments across action boundaries (e.g., tool output → llm_eval → variable update).

10. **`seq_map` causes solver timeouts when stored in intermediate variables** — the Lambda expression on complex Datatypes creates formulas too large for the guard feasibility solver. Pass `seq_map` results directly as tool call arguments in the same transition instead. See "Verification-Friendly Patterns" in `plan_dsl_syntax.md`.

11. **`to_z3` for dicts/lists uses deterministic default constants** (e.g., `z3.Const("__dv_DictMap_String_Int", ...)`) instead of `FreshConst`. This ensures two `to_z3` calls on the same Python value produce structurally equal Z3 expressions, which is critical for concrete equality checks like `seq_contains` in `_check_llm_eval_ensures`.

12. **`eval_z3` handles boolean formulas** — `And`, `Or`, `Not`, `Implies`, comparisons (`==`, `<`, `>=`, etc.), and `ite`. This enables Python-level evaluation of fully-concrete boolean expressions, avoiding Z3 solver issues with Array equality.

13. **`_free_vars` filters Z3-internal names** — names containing `!` (e.g., `mseq!5` from `make_seq`) are excluded. All downstream consumers (pgraph Use/Def facts, provenance tracking) are protected.

14. **Invoke transitions get globally unique intermediate states** — each `invoke` call gets a numbered intermediate state (`__invoke_{plan}_{n}`) and result variable (`__invoke_result_{plan}_{n}`). This prevents collisions when the same sub-plan is invoked multiple times from the same state with different guards.

15. **`hint` is mandatory for `llm_eval`** — the DSL parser rejects llm_eval blocks without a `hint` clause. Hints guide the LLM on what to compute.

16. **`count_at_most(pred, list, n)`**, **`count_at_least`**, **`count_equals`** — DSL builtins that expand to existential quantification over distinct indices. Used for payment count constraints. `count_at_most(pred, list, n)` → `NOT Exists(n+1 distinct indices satisfying pred)`.

17. **`llm_eval` uses `str` output field in DSPy** (not `dict`). The `_LLMEvalSignature.result_json` is typed as `str` and parsed manually. This avoids DSPy's `ChatAdapter` field-marker extraction issues with reasoning models (`reasoning_effort=medium/high`).

18. **`_check_llm_eval_ensures` returns `(bool, str)` diagnostics** — on failure, identifies which top-level conjuncts of the ensures clause failed, showing the original DSL source clause (not Z3 AST) for actionable LLM retry feedback.

19. **`_check_pre` catches type mismatches gracefully** — if `to_z3` fails due to a type mismatch between runtime values and expected parameter sorts (e.g., LLM-generated plan passes wrong variable), returns `False` instead of crashing.

20. **Sub-plan `Halt⊥` maps to PResult `halted()`** — when a sub-plan hits a postcondition violation (including llm_eval failure after all retries), and the sub-plan has declared halting states, it returns the `halted()` variant so the parent plan's `halted => { ... }` branch fires.

21. **TimeTravel: two-tier runtime recovery** (`enable_time_travel=True` on `AgentLoop`). When the executor hits repeated runtime errors (e.g., "Not enough seats"), instead of aborting:
    - **Tier 1 — Rewind**: Restore a previous state snapshot and let the executor retry with different choices. Completed WRITEs are replayed from cache (not re-executed). A failure summary is injected so the LLM avoids repeating the same mistake. **Rewind safety** is enforced via static value-flow analysis: a state S is safe to rewind to iff no output of S's transitions flows to the input of an already-executed WRITE downstream. This is precomputed once per plan in `_tt_precompute_rewind_safety`.
    - **Tier 2 — Incremental Replan**: When rewinds are exhausted (plan itself is under-specified), the runtime failure is fed back to the planner to generate a new plan for only the remaining sub-goals. Completed actions are treated as given facts; the replanned plan starts from the current variable bindings.
    - **Effective trace**: `effective_trace()` resolves `cached_from` references on cached WRITE events and strips `REWIND` events, producing a clean linear trace indistinguishable from a non-rewound execution. Spec checking consumes this effective trace.
    - **`ToolDef.mutates_state`**: Tools are classified as READ or WRITE via the `mutates_state` field. `ToolRegistry.write_actions` returns the set of WRITE tool names. The airline benchmark reads tau2's `MUTATES_STATE_ATTR` to populate this automatically.
    - CLI: `--time_travel`, `--max_rewinds N` (default 3), `--max_replans N` (default 1).

## Maintenance

**Keep `src/soteria/api/prompts/plan_dsl_syntax.md` in sync** whenever the DSL parser or compiler changes. This file is the LLM-facing reference for plan syntax and is used to generate plans. Changes to:
- Expression parser (`expr_parser.py`): update the grammar and expression sections
- Type system (`z3_types.py`, `data_model_transformer.py`): update the Types table
- List/dict operations (`z3_types.py`): update the Lists/Dicts sections
- `llm_eval` parsing (`dsl_parser.py`): update the LLM-Eval section

**Keep `airline_specs.py` in sync** when changing Z3 encodings. Specs that directly use Z3 operations (e.g., `z3.Length`) must be updated to use the corresponding helpers (e.g., `list_len` from `z3_types`). Use `proj(expr, field_name)` from `soteria.verify` for field access in specs (replaces the old `_z3_field` helper).

**Keep `common_mistakes.md` in sync** when adding new parser features or changing DSL semantics. This file is included in the planner prompt and guides LLMs to avoid known pitfalls.

**Solver limits**: `progress.py` sets Z3 solver timeout to 10s and memory to 64GB. Complex plans (e.g., `book_flight` with payment balance specs) may need these limits.

**Backward compatibility**: `compile.py` re-exports all public symbols from `z3_types`, `z3_eval`, `registry`, and `dsl_parser`. `from soteria.utils.compile import X` works. New code should import from the specific module directly.

## Testing

```bash
# Unit tests (list/dict encoding, all tiers)
python -m pytest tests/test_list_dict_encoding.py -v

# End-to-end verification (from benchmarks/tau2-bench/)
python verify_plan.py <plan_file> --no-specs
python verify_plan.py plans/airline/modify_flight.plan -v  # with specs
```

## Plan DSL Quick Reference

See `src/soteria/api/prompts/plan_dsl_syntax.md` for the full grammar. Key constructs:
- `plan main { inputs { ... } <states> accepting <s> halting <s> }`
- Guards: `guard_expr => { ... goto state }`
- Tool calls: `call tool(args)` / `invoke sub_plan(args) { accepted => ... halted => ... }`
- Updates: `var = $__result__` / `var = expr`
- List ops: `seq_len(s)`, `s[i]`, `make_seq(1,2,3)`, `seq_map(x -> f(x), s)`, `seq_fold_left(acc, x -> f(acc,x), init, s)`, `seq_contains(s, e)`, `seq_all(x -> pred(x), s)`, `seq_any(x -> pred(x), s)`, `seq_head(s)`, `seq_last(s)`, `seq_distinct(s)`, `seq_subset(s1, s2)`, `seq_set(s, i, v)`, `seq_reverse(s)`
- Dict: `d['key']`, `has_key(d, k)`, `dict_get_or(d, k, default)`, `dict_remove(d, k)`, `dict_keys_subset(d1, d2)`
- LLM eval: `llm_eval var: Type = infer(args) { hint 'instruction' ensures { ... } [var = expr] goto state }` — `hint` is **mandatory**
- Foreach: `foreach elem in list [when guard] { call tool(args) } var = $__foreach_results__ goto state`
- Counting: `count_at_most(pred, list, n)`, `count_at_least(pred, list, n)`, `count_equals(pred, list, n)` — expand to existential quantification over distinct indices
- Union recognizers: `Type.is_ctor(v)` — check which variant a Union value is (e.g., `Union3_CreditCard_GiftCard_Certificate.is_mid(v)` for gift card)
- Conditionals: `ite(cond, then, else)`
