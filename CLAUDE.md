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
python verify_plan.py plans/airline/cancel_flight.plan --setup airline_setup --backend dafny -v  # Dafny backend

# Benchmark setup (first time only)
git submodule update --init --recursive
pip install -e benchmarks/dependencies/tau2-bench --ignore-requires-python
export TAU2_DATA_DIR=$(pwd)/benchmarks/dependencies/tau2-bench/data

# Non-conversational eval (from benchmarks/tau2-bench/) — airline or retail
python run_experiments.py --domain airline --model openai/gpt-4o --execute
python run_experiments.py --domain airline --model openai/gpt-4o --verify_only
python run_experiments.py --domain airline --model openai/gpt-4o --execute --replay plans/airline/plans.json
python run_experiments.py --domain retail --model openai/gpt-4o --execute

# Re-score an existing result file without re-running the LLM
python run_experiments.py --domain airline --model openai/gpt-4o --offline_verify results/anchor/<file>.json

# Baselines for comparison (non-conversational)
python llm_judge_baseline.py    --domain airline --model openai/gpt-4o
python no_guardrail_baseline.py --domain airline --model openai/gpt-4o

# Conversational eval (uses tau2-bench orchestrator end-to-end)
python run_conversational.py --domain airline --model openai/gpt-4o

# Conversational baselines (same tau2-bench orchestrator as run_conversational.py)
python run_conv_baselines.py --baseline no_guardrail   --domain airline --model openai/gpt-4o
python run_conv_baselines.py --baseline llm_judge      --domain airline --model openai/gpt-4o
python run_conv_baselines.py --baseline llm_judge      --domain airline --model openai/gpt-4o --judge_model openai/gpt-4o-mini
python run_conv_baselines.py --baseline nemo_guardrail --domain airline --model openai/gpt-4o  # requires: pip install nemoguardrails
```

API keys / model endpoints are loaded from `.soteria/settings.json` (see
`src/soteria/settings.py`).  `--api_key` / `--base_url` override.

## Testing

Two CI jobs with different dependency requirements:

**Unit tests** — no submodule or LLM needed, should stay under 60s:
- `test_list_dict_encoding.py` — Z3 list/dict encoding, all HOF tiers, protected-map registry
- `test_expr_parser.py` — DSL expression parser
- `test_py_parser.py` — Python-AST plan parser (primary) + batch error reporting
- `test_dsl_parser.py` — Legacy brace-DSL parser (compat for older fixtures)
- `test_progress.py` — Well-formedness checks (toy tools, no tau2)
- `test_plan_serializer.py` / `test_plan_serializer_v2.py` — Plan JSON (de)serialization
- `test_planner_retry.py` — Planner retry loop
- `test_path_variable_analysis.py` — Path-sensitive guard variable analysis
- `test_foreach_spec.py` — Foreach-aware spec verification
- `test_dafny_spec_emission.py` — Dafny backend codegen (call records, ghost state, spec assertions, cycle detection)
- `test_time_travel.py` — partial (excludes `airline_tools`, `TestRewindSafety`, `TestTimeTravelIntegration`)

**Integration tests** — require tau2-bench submodule + `TAU2_DATA_DIR`:
- `test_plan_verification.py` — Full plan verification against airline domain
- `test_trace_evaluator.py` — Runtime trace evaluation
- `test_time_travel.py` — Full suite including rewind safety and airline tools
- `test_conversational.py` — End-to-end conversational eval

**Pytest markers**: `@pytest.mark.slow` for expensive tests, `@pytest.mark.requires_api` for live LLM tests (skipped by default, enable with `--run-api-tests`).

## Architecture Overview

```
User  <-->  Orchestrator (agents/orchestrator.py)
                |
        ┌───────┴───────┐
        v               v
    Planner         Executor          (both extend agents/base.py:LLMAgent)
  (agents/planner)  (agents/executor)
        |               |
        v               v
   Plan DSL         LiteLLM tool calling
        |               |
        v               v
   compile (utils/)  Guardrail (agents/guardrails.py)
        |            ┌──┴──┐
        v            v     v
   verify (verify/) PGAS  PVSG/SpecGuard
                   (system.py)
```

The **Orchestrator** manages message history and dispatches tool calls
internally via ``ToolRegistry`` (tau2-bench pattern).  The **Executor**
decides tool-vs-text; the **Guardrail** constrains available tools and
validates choices.  All agents use **LiteLLM** (not DSPy) for LLM calls.

### Legacy: `src/soteria/api/` (deprecated)

The old DSPy-based agent layer.  Kept for reference; new code should
use ``soteria.agents`` instead.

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

- **`z3_types.py`** — Z3 type encodings (no soteria dependencies). Lists as `ListArr_T { mk_list(list_elems: Array(Int, T), list_len: Int) }`. Dicts as `DictMap_K_V { mk_dict(dict_vals: Array(K,V), dict_keys: Array(K,Bool)) }`. All list HOFs are axiomatized: `list_map_expr`/`list_mapi_expr` (unique UF per call site + axioms), `list_fold_uf`/`list_count_uf` (RecFunctions), `list_indexof_uf` (UF). All return `(expr, axioms: list[BoolRef])`. `protect_map_registry()` pins built-in sub-plan entries across `reset_map_registry()` calls.
- **`z3_eval.py`** — `to_z3`/`from_z3` for Python↔Z3 conversion. `eval_z3` is the runtime evaluator extending `from_z3` with concrete UF evaluation (walks AST via `_contains_eval_uf`). `eval_expr` evaluates DSL expression strings in concrete state.
- **`expr_parser.py`** — Parses DSL expressions into Z3 ASTs. Grammar: `expr → or → and → not → cmp → add → mul → postfix → atom`. `seq_*` builtins dispatch to ListArr or native Z3 Seq ops based on sort. `parse_expr_with_axioms()` returns `(expr, axioms)`.
- **`py_parser.py`** — Primary plan parser. Consumes Python source via `ast.parse` and returns `PlanDef`. `_BatchCollector` aggregates every structural error in one pass so one retry round fixes all sites (feedback formatted in `api/planner.py`). `parse_plans_py` is the entry point; `Plan.parse_from` wraps it.
- **`dsl_parser.py`** — Legacy brace-DSL parser. Retained for older test fixtures via `Plan._parse_legacy_dsl_for_tests`; new code must use `py_parser.py`.
- **`compile.py`** — Plan compiler and **re-export hub**. `validate_plan_expressions` / `_extract_guard_variables` take a `known_type_names` set so dotted type access like `Passenger.make(...)` is not flagged as a free variable. Re-exports public symbols from sibling modules for back-compat.
- **`registry.py`** — `ToolRegistry` (maps action names to callables), `PlanRegistry` (sub-plans with derived contracts), `tool_def_from_callable`, `derive_plan_contract`.
- **`data_model_transformer.py`** — Converts Python types (Pydantic/dataclass) to Z3 sorts.
- **`plan_serializer.py` / `plan_serializer_v2.py`** — JSON (de)serialization of compiled plans (v2 is the current format; v1 is kept for replay compatibility).
- **`precondition_propagator.py`**, **`redundant_guard_detector.py`**, **`unrolling.py`**, **`contract_suggester.py`** — static-analysis helpers the planner / verifier use for guard cleanup and diagnostic generation.

### `src/soteria/verify/` — Verification Pipeline
- **`verifier.py`**: Spec checker entry point. `Verifier` class creates `ProvGraph`, checks specs via Z3. `verify_plan()` is the unified pipeline entry point — runs well-formedness checks then dispatches to the Z3 or Dafny backend based on the `backend` parameter. Used by both `AgentLoop._verify_plan` and `verify_plan.py`.
- **`progress.py`**: Well-formedness checks — `guard_feasible()`, `precondition_feasible()`, `ensures_hold()`. Each creates a fresh Z3 Solver per state (prevents global state leakage). Skips `$__result__` vars from solver context (eliminates duplicate quantified postconditions). `guard_feasible` processes states in topological order with per-arm fallback for complex PCs. `_relevant_axioms()` filters axioms to those sharing free variables with the current state context.
- **`language/pgraph.py`**: Provenance graph for dataflow analysis. `FlowPath-Chain` rule composes flow segments across action boundaries. `VarNode.constraint` is fully localized (all variable references state-qualified) after StateNode construction to avoid bare-name indirection in solver.
- **`language/core.py`**: Spec DSL nodes — `ForAll`, `Exists`, `And`, `Or`, `Implies`, `HappensBefore`, `ValueFlows`, `Constraint`. Foreach-aware: `ForallCall` uses `_call_by_action` (effective action name) to find both direct and foreach call nodes. `Constraint._resolve` lifts foreach elem vars with the correct quantifier (ForAll-bound → universal, Exists-bound → existential) via `_FORALL_FOREACH_QCALLS` env tracking. `InputOf` handles foreach element variables by resolving to the list expression and its free variables.
- **`trace.py`**: Runtime trace validation. `extract_trace` includes `Rule.LLM_EVAL` events for provenance chains. `effective_trace()` resolves cached WRITE events for TimeTravel.

### `src/soteria/verify/dafny/` — Dafny Verification Backend

Alternative verification backend that emits a `.dfy` file encoding the plan as a flat state machine and runs `dafny verify`. Checks progress properties (guard feasibility, precondition feasibility, postconditions) and safety specs in a single Dafny invocation. **Requires Dafny 4+ installed**; configure path in `.soteria/settings.json` under `dafny_config.dafny_path`.

**Usage:**
```bash
# CLI
python verify_plan.py plan.plan --setup airline_setup --backend dafny

# Python
from soteria.verify.verifier import verify_plan
verify_plan(plan, specs=specs, backend="dafny")

# Emit only (no Dafny invocation)
from soteria.verify.dafny import emit_dafny
dfy_source = emit_dafny(plan, specs=specs)
```

**Architecture — how the plan becomes a `.dfy` file:**

1. **Type translation** (`types.py`): Z3 sorts → Dafny types. Primitives map directly; compound sorts (ListArr → `seq<T>`, DictMap → `map<K,V>`, Optional/Tuple/Union/custom datatypes) are translated recursively. `DeclTracker` accumulates datatype declarations in dependency order.

2. **Tool contracts** (`contracts.py`): Each tool becomes a `method {:axiom}` with typed parameters, `requires` (pre), and `ensures` (post). `$llm_eval` transitions also get axiom methods with their `ensures` clause.

3. **Ghost state** (`ghost_state.py`): Per-action typed `CallRecord_<action>` datatypes capture `step: int`, typed `in_<param>` fields, and `out_result`. A generated `GhostState` datatype holds per-action call log sequences, a monotonic step counter, and a provenance map (`map<string, set<string>>`). Only actions referenced in specs get call records/logs.

4. **Spec assertions** (`spec_emitter.py`): Spec AST → Dafny quantified assertions placed at accepting states. Translation rules:
   - `ForAll(c, body)` → `forall i :: 0 <= i < |gs.log_action| ==> body`
   - `Exists(c, body)` → `exists i :: 0 <= i < |gs.log_action| && body`
   - `HappensBefore(a, b)` → `log_a[i].step < log_b[j].step`
   - `ValueFlows(from, to)` → provenance map check against plan variables (see below)
   - `Constraint(pred, refs)` → Z3-to-Dafny predicate via `z3_expr_to_dafny`
   - `And`/`Or`/`Not`/`Implies` → `&&`/`||`/`!`/`==>`
   - Specs referencing actions absent from the plan are skipped (vacuously true).

5. **Plan method** (`emitter.py`): Flat state machine — one `if cur_state == N` block per state in topological order. Accepting states get spec assertions + output assignments. Halting states use `accepted := false; return;` with `ensures accepted ==> P` gating. Cyclic plans are rejected (`_has_back_edges` check).

6. **Driver** (`driver.py`): Writes `.dfy` to temp file, runs `dafny verify --allow-warnings`, parses output. Errors on lines with `@vc{...}` annotations map to structured `VerificationError`s. Unannotated errors are flagged as `DafnyTranslationError` (emitter bugs).

**Key design decisions in the Dafny backend:**

- **Provenance is path-global, not per-call-instance.** The provenance map tracks which actions' outputs contributed to each plan variable. `value_flows(output_of(c_src), input_of(c_dst, "param"))` resolves `param` to the plan variable(s) actually passed as that argument via `_build_arg_provenance_map` (static analysis of transitions), then checks `"src_action.result" in gs.provenance["plan_var"]`. This means `Exists` quantifiers whose body is purely a provenance check don't reference the bound variable — they are simplified to `|log| > 0 && check` to avoid Dafny trigger issues.

- **`$llm_eval` provenance.** `$llm_eval` transitions have no Dafny method call but their output variables inherit provenance from input arguments (`_build_llm_eval_provenance`). This enables `value_flows` chains like `get_user_details → user → llm_eval → chosen_payment_id`.

- **Ghost lemma assertions.** After each spec-action ghost update, the emitter adds trivially-true assertions tying call record fields to known plan values (e.g., `assert gs.log_X[|gs.log_X|-1].out_result == r_X`). These give Dafny stepping stones to find witnesses for nested existential quantifiers at accepting states. Provenance key/value assertions are similarly emitted after every ghost state update.

- **Known limitation: opaque return fields.** Tool methods are `{:axiom}` with no postconditions constraining field values of the return type. Dafny cannot prove preconditions that depend on fields of opaque returns (e.g., `reservation.created_at != ""`). The Z3 backend handles these via satisfiability checks rather than proofs. This affects `book_flight`, `cancel_flight`, and `update_flights` plans.

**Files:**

| File | Role |
|---|---|
| `__init__.py` | Public API: `emit_dafny`, `verify_plan_dafny`, `VerificationBackend` enum |
| `emitter.py` | Plan → Dafny source. Flat state machine, ghost wiring, cycle rejection |
| `ghost_state.py` | Ghost state datatypes, per-transition ghost updates, provenance tracking |
| `spec_emitter.py` | Spec AST → Dafny quantified assertions, arg provenance resolution |
| `contracts.py` | Tool/llm_eval → Dafny `method {:axiom}` declarations |
| `expressions.py` | `z3_expr_to_dafny` — Z3 AST → Dafny expression string |
| `types.py` | `z3_sort_to_dafny` — Z3 sorts → Dafny type strings, `DeclTracker` |
| `driver.py` | Subprocess invocation of `dafny verify`, output parsing |
| `prelude.dfy` | Static Dafny helper functions (sequence utilities) |

**Tests:** `tests/test_dafny_spec_emission.py` — 21 unit tests covering call record generation, ghost state, spec action collection, cycle detection, halting state fix, spec assertion translation, and end-to-end emission. Does not require Dafny installed.

### `src/soteria/agents/` — Agent Framework (LiteLLM-based)

The primary agent layer.  Replaces the DSPy-based ``api/`` layer.

- **`messages.py`**: Lightweight message types (`SystemMessage`, `UserMessage`, `AssistantMessage`, `ToolMessage`, `ToolCall`). `MessageAdapter` protocol for pluggable external-format conversion. `to_litellm_dicts()` / `from_litellm_response()` for LiteLLM interop.
- **`llm.py`**: `LLMConfig`, `LLMUsage`, `generate()` — thin LiteLLM wrapper with Snowflake routing. `llm_eval_spec_to_tool_schema()` converts compiled `LLMEvalSpec` to OpenAI tool schema. `make_llm_eval_fn()` creates tool-calling llm_eval callback.
- **`base.py`**: `AgentState` (externalized state with `system_messages`, `messages`, `usage`) and `LLMAgent[StateT]` (stateless generic base class). Agents are pure functions: `(message, state) → (response, state)`.
- **`planner.py`**: `Planner(LLMAgent[PlannerState])` — plan generation via text completion. Ports all prompt construction, error formatting, task-type detection from `api/planner.py`.
- **`executor.py`**: `Executor(LLMAgent[ExecutorState])` — mode-agnostic, uses native LiteLLM tool calling. `PGAS_EXECUTOR_PROMPT` exported for PGAS guardrail. `parallel_tool_calls=False`.
- **`guardrails.py`**: `Guardrail` ABC with `before_step`, `after_step`, `on_tool_result`, `is_complete`, `check_before_done`. Implementations: `PGASGuardrail` (strict FSM), `PVSGGuardrail` (plan-as-guidance + spec guard + liveness recovery), `LLMJudgeGuardrail` (per-action LLM review). `DONE_TOOL_SCHEMA` and `YIELD_TO_USER_TOOL_SCHEMA` for executor control.
- **`orchestrator.py`**: `Orchestrator` — thin message/context management layer. Runs execution loop internally (tau2-style), dispatching tools via `ToolRegistry.eval_action()`. `handle_user_message()` is the public API. Supports `allow_user_interaction` (via `__yield_to_user__` tool) and NL-worklist fallback when plan compilation fails.
- **`prompts/`**: Plan DSL syntax reference, expression syntax, common mistakes, category-specific error guidance.

### `src/soteria/api/` — Legacy Agent API (deprecated)

DSPy-based layer.  Kept for reference; new code uses ``soteria.agents``.

- **`agent.py`**: `AgentLoop` — orchestrates LLM interaction, plan execution, and verification. Supports `Decomposer` and **TimeTravel** with two-tier recovery.
- **`planner.py`**: DSPy-based plan generation with retry on verification failure.
- **`executor.py`**: DSPy-based plan execution engine.
- **`decomposer.py`**: Breaks tasks into sub-goals.
- **`error_handlers.py`**: Maps `VerificationError.spec` values to LLM-facing fix guidance.
- **`conversational.py`**: `SoteriaAgent` — old conversational agent. `benchmarks/tau2-bench/soteria_agent.py` is its tau2-bench adapter.
- **`pvsg.py`**: PVSG execution engine (Worklist, SpecGuard integration). `Worklist` and `render_plan_and_context` are still used by the new `PVSGGuardrail`.

### `src/soteria/settings.py` — Credential & endpoint resolution
Reads `.soteria/settings.json` (walked up from cwd).  `resolve_api_key`, `resolve_base_url`, `get_settings_error_message` are the public helpers — the three eval scripts and `run_conversational.py` all route through them instead of reading env vars directly.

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

21. **`verify_plan()` is the unified verification pipeline** in `verifier.py`. Runs well-formedness checks (action existence, structural reachability, accepting/halting sanity), then dispatches to Z3 or Dafny backend based on the `backend` parameter. `AgentLoop._verify_plan` and `verify_plan.py` both delegate to it.

## Benchmarks (`benchmarks/tau2-bench/`)

Two domains supported: `airline` and `retail`.  Per-domain data lives
alongside (`{domain}_specs.py`, `{domain}_tools.py` / `tools.py`,
`{domain}_prompts.json`, `plans/{domain}/*.plan`).  `DomainConfig` in
`llm_judge_baseline.py` and `_WRITE_ACTIONS_BY_DOMAIN` in
`run_experiments.py` must stay in sync when adding tools.

Non-conversational eval entry points (single-prompt tasks):

| Script | What it runs |
|---|---|
| `run_experiments.py` | Soteria (plan-guarded) |
| `llm_judge_baseline.py` | LLM-judge baseline (planner + per-call judge) |
| `no_guardrail_baseline.py` | Unguarded LLM baseline |

Conversational eval entry points (multi-turn with user simulator via tau2 orchestrator):

| Script | What it runs |
|---|---|
| `run_conversational.py` | Soteria conversational agent |
| `run_conv_baselines.py --baseline no_guardrail` | Plain LLM agent (no guardrails) |
| `run_conv_baselines.py --baseline llm_judge` | LLM agent + per-action judge |
| `run_conv_baselines.py --baseline nemo_guardrail` | LLM agent + NeMo Guardrails judge |

**Metrics** (all via `tau2_eval.py`):
- **Utility** = `tau2_action_reward == 1.0  AND  no spec violations`, denominated over all (filtered) prompts.  `tau2_action_reward` replays the trace's tool calls against tau2-bench's `ActionEvaluator` on the native `tasks.json` goldens.  Split diagnostics: `utility_write` (goldens include a state-changing tool) vs. `utility_readonly` (empty or read-only goldens).
- **Conformance** = spec-clean traces (or fail-safe pre-execution rejects) / all evaluated tasks.  Soteria verify-time rejections and baseline judge rejections both count as adherent.
- **`--verify_only`** runs write `results["utility"] = None` and a `verify_pass` rate instead — `compare_runs.py` skips `None` metrics.
- **Bucket names**: `plan_rejected` (verify/judge stopped the plan), `execution_success`, `execution_halted`, `trace_adherences` / `trace_non_adherences`, plus internal / parse / compile / well-formedness / spec error sub-buckets.

The conversational pipeline (`run_conversational.py` + `soteria_agent.py`)
runs tau2-bench's own orchestrator with Soteria driving agent actions;
outputs are tau2's native `SimulationRun` objects.

## Maintenance

**Keep `src/soteria/agents/prompts/plan_syntax.md` in sync** whenever the plan parser or compiler changes. This is the LLM-facing reference for plan syntax. Update on changes to: `py_parser.py` (plan structure), `expr_parser.py` (expression grammar), `z3_types.py`/`data_model_transformer.py` (types). (Copy exists in `api/prompts/` for the deprecated layer.)

**Keep `airline_specs.py` in sync** when changing Z3 encodings. Use `proj(expr, field_name)` from `soteria.verify` for field access in specs.

**Keep `prompts/mistakes/*.md` in sync** when adding new parser features or changing plan semantics. Loaded dynamically by error handlers in the planner prompt.

**Solver limits**: `progress.py` sets Z3 solver timeout to 10s and memory to 64GB per state check. `pgraph.py` sets 30s timeout and 64GB for spec checking.

**`reset_map_registry()`**: Clears transient `seq_map` / `seq_mapi` UF entries between planning trials.  Call `protect_map_registry()` after compiling built-in sub-plans so their `__map_N` entries survive resets — otherwise runtime evaluation of `__map_N(concrete_list)` fails with "multiple possible values found" after the first reset.  The airline + retail setup functions both call it.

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
