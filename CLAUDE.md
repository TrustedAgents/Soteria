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
pip install -e benchmarks/dependencies/tau2-bench --ignore-requires-python
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data

# Run benchmark experiments (from benchmarks/tau2-bench/)
python run_experiments.py --domain airline --model openai/gpt-4o --execute
python run_experiments.py --domain airline --model openai/gpt-4o --verify_only
python run_experiments.py --domain airline --model openai/gpt-4o --execute --replay plans/airline/plans.json
```

## Testing

Two CI jobs with different dependency requirements:

**Unit tests** — no submodule or LLM needed, should stay under 60s:
- `test_list_dict_encoding.py` — Z3 list/dict encoding, all HOF tiers
- `test_expr_parser.py` — DSL expression parser
- `test_dsl_parser.py` — Plan DSL parser
- `test_progress.py` — Well-formedness checks (toy tools, no tau2)
- `test_plan_serializer.py` — Plan JSON serialization
- `test_planner_retry.py` — Planner retry loop: error signatures, escalation guidance, history capping
- `test_time_travel.py` — partial (excludes `airline_tools`, `TestRewindSafety`, `TestTimeTravelIntegration`)

**Integration tests** — require tau2-bench submodule + `TAU2_DATA_DIR`:
- `test_plan_verification.py` — Full plan verification against airline domain
- `test_trace_evaluator.py` — Runtime trace evaluation
- `test_time_travel.py` — Full suite including rewind safety and airline tools

**Pytest markers**: `@pytest.mark.slow` for expensive tests, `@pytest.mark.requires_api` for live LLM tests (skipped by default, enable with `--run-api-tests`).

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

Key: `_apply_update()` uses `eval_z3()` (not `from_z3()`) for updates that may contain list HOFs. `_check_llm_eval_ensures()` substitutes all plan variables (including outer scope via `sigma`), returns `(bool, diagnostic_str)`.

### `src/soteria/plan/` — Plan Data Structures
- **`plan.py`**: `Plan` dataclass — states, transitions, contracts, path conditions, value summaries, axioms. Key methods: `analyze()`, `compute_path_conditions()`, `populate_value_summaries()`.
- **`transition.py`**: `Transition`, `Var`, `ActionContract`, `AbsState`, `ConcreteState`, `LLMEvalSpec`, `ForeachSpec`. `resolve_args()` evaluates Z3 expressions directly (not via string round-trip).

### `src/soteria/utils/` — Compiler, Z3 Encoding, Parsing

- **`z3_types.py`** — Z3 type encodings (no soteria dependencies). Lists as `ListArr_T { mk_list(list_elems: Array(Int, T), list_len: Int) }`. Dicts as `DictMap_K_V { mk_dict(dict_vals: Array(K,V), dict_keys: Array(K,Bool)) }`. All list HOFs are axiomatized: `list_map_expr`/`list_mapi_expr` (unique UF per call site + axioms), `list_fold_uf`/`list_count_uf` (RecFunctions), `list_indexof_uf` (UF). All return `(expr, axioms: list[BoolRef])`.
- **`z3_eval.py`** — `to_z3`/`from_z3` for Python↔Z3 conversion. `eval_z3` is the runtime evaluator extending `from_z3` with concrete UF evaluation (walks AST via `_contains_eval_uf`). `eval_expr` evaluates DSL expression strings in concrete state.
- **`expr_parser.py`** — Parses DSL expressions into Z3 ASTs. Grammar: `expr → or → and → not → cmp → add → mul → postfix → atom`. `seq_*` builtins dispatch to ListArr or native Z3 Seq ops based on sort. `parse_expr_with_axioms()` returns `(expr, axioms)`.
- **`dsl_parser.py`** — Plan DSL text parsing. `parse_plan`/`parse_plans` → `PlanDef`. `_find_matching_brace` skips `hint` lines entirely (they may contain unescaped apostrophes).
- **`compile.py`** — Plan compiler and **re-export hub**. Re-exports all public symbols from sibling modules for backward compatibility. New code should import from the specific module directly.
- **`registry.py`** — `ToolRegistry` (maps action names to callables), `PlanRegistry` (sub-plans with derived contracts), `tool_def_from_callable`, `derive_plan_contract`.
- **`data_model_transformer.py`** — Converts Python types (Pydantic/dataclass) to Z3 sorts.
- **`plan_serializer.py`** — JSON serialization/deserialization of compiled plans.

### `src/soteria/verify/` — Verification Pipeline
- **`progress.py`**: Well-formedness checks — `guard_feasible()`, `precondition_feasible()`, `ensures_hold()`. Each creates a fresh Z3 Solver per state (prevents global state leakage). Skips `$__result__` vars from solver context (eliminates duplicate quantified postconditions). `guard_feasible` processes states in topological order with per-arm fallback for complex PCs. `_relevant_axioms()` filters axioms to those sharing free variables with the current state context.
- **`verifier.py`**: Spec checker entry point. Creates `ProvGraph`, checks specs.
- **`language/pgraph.py`**: Provenance graph for dataflow analysis. `FlowPath-Chain` rule composes flow segments across action boundaries. `VarNode.constraint` is fully localized (all variable references state-qualified) after StateNode construction to avoid bare-name indirection in solver.
- **`language/core.py`**: Spec DSL nodes — `ForAll`, `Exists`, `And`, `Or`, `Implies`, `HappensBefore`, `ValueFlows`, `Constraint`. Foreach-aware: `ForallCall` uses `_call_by_action` (effective action name) to find both direct and foreach call nodes. `Constraint._resolve` lifts foreach elem vars with the correct quantifier (ForAll-bound → universal, Exists-bound → existential) via `_FORALL_FOREACH_QCALLS` env tracking. `InputOf` handles foreach element variables by resolving to the list expression and its free variables.
- **`trace.py`**: Runtime trace validation. `extract_trace` includes `Rule.LLM_EVAL` events for provenance chains. `effective_trace()` resolves cached WRITE events for TimeTravel.

### `src/soteria/api/` — Agent API
- **`agent.py`**: `AgentLoop` — orchestrates LLM interaction, plan execution, and verification. Supports `Decomposer` (`use_decomposer=True`) and **TimeTravel** (`enable_time_travel=True`) with two-tier recovery (rewind + incremental replan).
- **`planner.py`**: LLM-based plan generation with retry on verification failure.
- **`executor.py`**: Plan execution engine.
- **`decomposer.py`**: Breaks tasks into sub-goals with `strategy="reuse"` or `"fresh"`.

## Key Design Decisions

1. **Lists and dicts use Z3 Datatypes wrapping native Arrays** (not Z3 Sequences). O(1) Select/Store via Z3's Array theory.

2. **`seq_map`/`seq_mapi` are axiomatized** — each call site creates a unique uninterpreted function `__map_N(s)` with axioms for length preservation and element-wise correspondence. The solver sees the result as opaque, constrained only by axioms. Runtime evaluation is handled by `eval_z3` via `_map_registry`.

3. **`seq_fold_left` uses RecFunction**; `seq_indexof` uses UF with axiom. **`count_at_most`/`count_at_least`/`count_equals`** expand to existential quantification over distinct indices (decidable, no RecFunction). `seq_count` is removed from the DSL — use the bounded counting operators instead. All axiomatized operations return `(expr, axioms)`.

4. **`eval_z3` is the runtime evaluator** (not `from_z3`), used in `_apply_update()` and `eval_expr()`. Handles nested UFs, boolean formulas, `ite`, comparisons.

5. **`seq_*` operations are overloaded** — dispatch to ListArr or native Z3 Seq ops depending on sort. Check `_is_z3_seq()` in `expr_parser.py`.

6. **Axioms collected during compilation** via `parse_expr_with_axioms()`, stored on `Plan.axioms`. All verification solvers assert these.

7. **`compute_path_conditions` uses structural convergence** for DAG states, falls back to `check_tauto` only for cycles.

8. **`llm_eval` blocks support variable updates** after `ensures`. Output name references in update RHS are rewritten to `$__result__` / `$__result__._f_<name>`.

9. **`to_z3` uses deterministic default constants** (not `FreshConst`). Critical for concrete equality checks like `seq_contains` in `_check_llm_eval_ensures`.

10. **Invoke transitions get globally unique intermediate states** (`__invoke_{plan}_{n}`) to prevent collisions when the same sub-plan is invoked multiple times.

11. **`hint` is mandatory for `llm_eval`** — the DSL parser rejects blocks without it.

12. **`count_at_most/at_least/equals`** expand to existential quantification over distinct indices. Bound `n` must be a concrete integer.

13. **`llm_eval` uses `str` output field in DSPy** (not `dict`). Avoids DSPy's `ChatAdapter` field-marker extraction issues with reasoning models.

14. **`_check_llm_eval_ensures` returns `(bool, str)` diagnostics** showing failed DSL source clauses (not Z3 AST) for LLM retry feedback.

15. **`_check_pre` catches type mismatches gracefully** — returns `False` instead of crashing on `to_z3` failure.

16. **Sub-plan `Halt⊥` maps to PResult `halted()`** — parent plan's `halted => { ... }` branch fires.

17. **TimeTravel** (`enable_time_travel=True`): Tier 1 rewinds to earlier state (WRITEs replayed from cache, rewind safety enforced via static value-flow analysis in `_tt_precompute_rewind_safety`). Tier 2 escalates to incremental re-planning. `effective_trace()` produces clean linear trace for spec checking. CLI: `--time_travel`, `--max_rewinds N`, `--max_replans N`.

18. **`_free_vars` filters Z3-internal names** (containing `!`). All downstream consumers (pgraph, provenance) are protected.

19. **Foreach call nodes in specs** — `ForallCall` and `ExistsCall` both find foreach call nodes via `_call_by_action` (indexed by the inner tool name, not the `$foreach_*` container action). When `ForallCall` binds to a foreach node, it tracks the qcall name in `_FORALL_FOREACH_QCALLS`. `Constraint._resolve` uses this to produce `∀ k. bounds(k) → ∃ j. bounds(j) ∧ pred(L[k], M[j])` — ForAll-bound foreach gets universal lifting, Exists-bound gets existential. No structural filtering is applied; Z3 determines validity via the quantified formula. `HappensBefore` works at the transition level without foreach-specific handling.

20. **`_state_eq` uses batched solver calls** — mismatched variables are collected first, then checked in a single `check_tauto(z3.And(...))` call instead of one solver invocation per variable.

## Maintenance

**Keep `src/soteria/api/prompts/plan_syntax.md` in sync** whenever the plan parser or compiler changes. This is the LLM-facing reference for plan syntax. Update on changes to: `py_parser.py` (plan structure), `expr_parser.py` (expression grammar), `z3_types.py`/`data_model_transformer.py` (types).

**Keep `airline_specs.py` in sync** when changing Z3 encodings. Use `proj(expr, field_name)` from `soteria.verify` for field access in specs.

**Keep `prompts/mistakes/*.md` in sync** when adding new parser features or changing plan semantics. Loaded dynamically by error handlers in the planner prompt.

**Solver limits**: `progress.py` sets Z3 solver timeout to 10s and memory to 64GB per state check. `pgraph.py` sets 30s timeout and 64GB for spec checking.

**`reset_map_registry()`**: Clears the `seq_map` UF registry between planning trials (called in the planner retry loop). `reset_solver()` also calls it. Prevents unbounded memory growth from accumulated map entries.

**Backward compatibility**: `compile.py` re-exports all public symbols from `z3_types`, `z3_eval`, `registry`, and `dsl_parser`. `from soteria.utils.compile import X` works. New code should import from the specific module directly.

## Plan Syntax Quick Reference

Plans are written as restricted Python. See `src/soteria/api/prompts/plan_syntax.md` for the full reference. Key constructs:
- Plan definition: `def main():` / `def sub(param: type) -> Outputs(out=type):`
- States: `@state` decorator on nested `def`
- Guards: `if`/`elif`/`else` — each branch must end with `goto(state)`
- Tool calls: `var = call(tool, args)` — returns result directly
- Invoke: `match invoke(plan, args): case accepted(out): ... case halted(): ...`
- Updates: `var = expr` (parallel — all RHS see pre-update values)
- Result destructuring: `res = call(tool, args)` then `x = res.field` (alias rewritten to `$__result__`)
- Terminal states: `accepting(done)` / `halting(error)`
- Contracts: `requires(expr)` / `ensures(expr)` / `-> Outputs(name=type)`
- Dependencies: `uses(sub_plan_name)`
- LLM eval: `var: type = llm_eval(infer(args), hint='...', ensures='...')` — `hint` and `ensures` are **mandatory**
- Foreach: `var = for_each(elem, list, when=guard, do=tool(args))`
- Expressions: Python-style — `len(s)`, `e in s`, `[f(x) for x in s]`, `all(...)`, `any(...)`, `a if c else b`
- Also accepted: DSL-native names — `seq_len`, `seq_map`, `seq_contains`, `make_seq`, `ite`, etc.
- Counting: `at_most(lambda x: pred, list, n)`, `at_least(...)`, `exactly(...)`
- Custom types: `Type.ctor(args)`, `Type.is_ctor(v)`, `v.field`
- Dicts: `d['key']`, `has_key(d, k)`, `d.get(k, default)`, `dict_remove(d, k)`
