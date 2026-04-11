# Soteria — Project Status

## Objective

Build a framework that makes LLM agents **provably reliable** through formal verification and runtime enforcement. The thesis: instead of hoping an agent does the right thing, *prove* the structure of what it is allowed to do before execution begins, then enforce that structure at runtime.

The framework has two complementary components:

- **Verifier** — offline, static. Before any tool is called, a Z3 SMT solver proves the plan is well-formed: all transitions are reachable, all tool preconditions are satisfiable from the state where they fire, postconditions hold at accepting states, and user-supplied safety specs (ordering, value-flow, counting) are satisfied by the plan's dataflow graph.

- **Enforcer** — online, dynamic. The Plan-Guarded Agentic System (PGAS) runs the verified plan. The LLM proposes tool calls; the PGAS checks which transitions are enabled (guard satisfied, precondition met), suppresses any call that doesn't match, and checks postconditions after each call. The agent physically cannot deviate from the verified plan.

The general approach is domain-agnostic. The airline benchmark is a proof-of-concept; the same framework applies to any tool-using agent.

---

## Current Status

### What Is Implemented and Working

**Plan DSL and Compiler** (`utils/`)
- A full text DSL for writing FSM-based plans with typed state variables
- Expression parser with Z3 compilation, supporting lists, dicts, lambdas (map, fold, count), and union types
- Plan compiler with iterative type-context propagation; compiles to Z3 datatypes
- `llm_eval` blocks for delegating sub-decisions to the LLM with verifiable postconditions
- `foreach` blocks for parallel tool batching over collections
- `invoke` for hierarchical sub-plan composition

**Verification Pipeline** (`verify/`)
- Guard feasibility: no dead transitions
- Precondition feasibility: tool preconditions are reachable
- Postcondition ensures: output contracts hold at accepting states
- Spec DSL: `ForAll`, `Exists`, `HappensBefore`, `ValueFlows`, `Constraint` — with Z3 Fixedpoint-based provenance graph
- Well-formedness checks for structural reachability (fast, no solver) with cycle-aware fallback

**Runtime Enforcement** (`system.py`)
- Rules 1–6 fully implemented (Step, Invoke, Call, Drop, Continue, Auto-fire)
- Runtime guard evaluation, postcondition checking, state updates via `eval_z3`
- Trace recording with full provenance for offline spec validation

**Agent API** (`api/`)
- `AgentLoop`: orchestrates plan generation → verification → execution with retry logic
- `Planner`: LLM-based DSL plan generation via DSPy, with verification-feedback retry loop
- `Decomposer`: optional task → sub-goals decomposition that guides the planner
- `Executor`: drives the LLM step-by-step during plan execution
- Telemetry: token counts, timing, attempt counts

**Benchmark** (`benchmarks/tau2-bench/`)
- Airline domain: 13 tools, 4 plan types (modify, book, compensate, cancel), ~40 safety specs
- Experiment runner with plan replay, checkpointing, offline trace validation
- Two baselines: LLM-as-judge, no-guardrail
- Prompts for plan generation cached for reproducibility

### What Is Partially Implemented

- **`unrolling.py`**: Loop unrolling utility (used in the verifier path for some loop-heavy plans); coverage unclear.
- **`visualize.py`**: Plan graph visualization; exists but not wired into any standard workflow.
- **`decomposer.py`**: Working but lightly tested; sub-goal composition with `strategy="reuse"` and `"fresh"` is functional but the interaction with the planner's retry loop is brittle.
- **Trace-based spec validation** (`verify/trace.py`): Implemented but only exercised in the benchmark, not in the test suite.

### What Is Not Implemented

- **CI/CD**: GitHub Actions CI added (unit + integration jobs); TimeTravel tests included
- **Multi-domain benchmarks**: Only airline; no generalization evidence across other domains
- **Spec inference**: All specs are hand-written; no automation to derive safety specs from policy documents or examples
- **Interactive tooling**: No REPL, no plan debugger, no step-through visualization of guard evaluation
- **Distributed / multi-agent scenarios**: PGAS is single-threaded; no coordination between multiple concurrent plan-guarded agents

---

## In Progress

### TimeTravel — Runtime Rewind + Incremental Replan
([feat/rewind-replan](https://github.com/TrustedAgents/Soteria/tree/feat/rewind-replan))

**Problem**: Task 8 failed with "Not enough seats on flight HAT139" — the executor was stuck at the same plan state, unable to go back and pick a different flight. The plan's `llm_eval` ensures clause could not check seat availability because Z3 can't handle the nested formula over `DirectFlight.available_seats`.

**Solution**: Two-tier runtime recovery for under-specified plans.

- **Tier 1 — Rewind**: On repeated runtime errors (>5x), present all safe rewind targets to the executor LLM and let it choose where to go back. READs and LLM-Evals are re-executed; completed WRITEs are replayed from cache. Rewind safety enforced via static value-flow analysis on the plan graph (`_tt_precompute_rewind_safety`).
- **Tier 2 — Incremental Replan**: When rewinds are exhausted, feed the runtime error back to the planner to generate a new plan for only the remaining sub-goals. Completed actions are treated as given facts.

**Key design decisions**:
- `ToolDef.mutates_state`: classifies tools as READ/WRITE. `ToolRegistry.write_actions` returns the WRITE set. Airline benchmark reads tau2's `MUTATES_STATE_ATTR` automatically.
- `Rule.REWIND` + `Snapshot` + `TraceEvent.cached_from`: execution model extensions.
- `effective_trace()`: resolves `cached_from` refs and strips REWIND events → clean trace indistinguishable from non-rewound execution. Spec checking consumes this.
- LLM-guided target selection: all safe targets presented via `available_actions`; LLM picks one or `__give_up__` (escalate to Tier 2). Invalid choices fall back to most recent safe target.
- Disabled by default: `--time_travel`, `--max_rewinds N`, `--max_replans N`.

**Files**: `schemas.py`, `registry.py`, `system.py`, `agent.py`, `tools.py`, `run_experiments.py`, `ci.yml`. Tests: `tests/test_time_travel.py` (20 unit + 1 API integration skipped by default).

---

### PR #1 — Structured Plan Generation + Expression-Level Error Localization
([feat/json-plan-generation](https://github.com/TrustedAgents/Soteria/pull/1))

**Change 1 — JSON intermediary for plan generation** (`utils/plan_serializer.py`, `api/prompts/plan_json_format.md`):

The `Planner` currently asks the LLM to produce free-form DSL text. This leads to ~20 categories of structural mistakes (wrong brace nesting, missing keywords, invalid state names) that cost retries before the actual logic is even evaluated.

The fix replaces the DSL text output field with a structured JSON output matching the `PlanDef` schema. A new `plan_serializer.py` module converts JSON → `PlanDef` → DSL text deterministically. This removes the entire class of structural syntax errors from the retry loop.

**Change 2 — Expression-level error localization** (`utils/compile.py`):

Compilation errors currently surface as generic exceptions with no indication of *which* expression caused the problem. A new `validate_plan_expressions()` function pre-validates all guard, update, ensures, and requires strings before full compilation, returning messages of the form:

```
In plan 'modify_flight' transition check_eligibility -> confirmed (guard):
  'balance >= 0 and reservation.status = "confirmed"': unexpected '='
```

This gives the LLM precise feedback for targeted fixes rather than forcing a full plan rewrite.

---

## Ways to Improve

### 1. Close the Reliability Gap: Runtime Monitoring for LLM Steps

**Problem**: Transition Rules 1 and 5 (the LLM generating text without a tool call) have no formal constraint. The verifier only proves the structure of tool-call paths; free-text LLM outputs are unconstrained.

**Fix**: Add a `monitor` DSL construct that attaches lightweight semantic guards to LLM step outputs — e.g., "the LLM's response at this state must not contain flight numbers not in the reservation". Implement as a post-step assertion evaluated by the LLM or a classifier, with plan-level halting on violation.

---

### 2. Stronger Enforcement: Tool Postcondition Contracts on Actual Implementations

**Problem**: The verifier checks that the _plan's_ symbolic state satisfies postconditions, but the _actual tool implementation_ is a black box. If `get_reservation_details` returns a `Reservation` that violates the postcondition declared on the tool, the system halts (Rule 3b) but had no pre-execution way to know the implementation was wrong.

**Fix**: Add an optional lightweight specification layer for tool implementations (using e.g. property-based testing or runtime contracts from `beartype`/`pydantic`). Surface postcondition violations during tool registration testing, not just at execution time.

---

### 3. Solver Scalability: Modular Verification

**Problem**: Complex plans (e.g., `book_flight` with payment balance specs) push Z3 to its limits (10s timeout, 64 GB memory). The entire plan is verified as a monolithic formula.

**Fixes**:
- **Modular verification**: verify sub-plans independently; assume their contracts when verifying the parent. This is the intended role of `PlanRegistry` but the guard feasibility/precondition checks don't yet exploit sub-plan contracts to simplify the formula.
- **Abstraction of list HOFs**: `seq_fold_left` with `RecFunction` unfolding is expensive on large lists. Consider bounded unrolling (up to a concrete depth) for the most common cases, falling back to the axiomatized UF only when needed.
- **Caching compiled Z3 ASTs**: `compile_plan()` re-parses and re-compiles every run. Cache compiled plans keyed by content hash.

---

### 4. Plan Generation Reliability

**Problem**: The `Planner` generates DSL text that may have syntax errors or semantic mismatches (wrong variable types, missing `hint` clauses, invalid guards). Multiple retries are needed per plan, each consuming tokens and time.

**Current mitigation (in PR #1)**: JSON intermediary eliminates structural DSL syntax errors; expression-level localization improves retry signal quality.

**Remaining fixes**:
- **Incremental plan construction**: Rather than generating the full plan in one shot, generate state by state with in-loop validation. Each state block is verified before moving to the next.
- **Semantic feedback loop in the prompt**: Make verification error objects structured (YAML/JSON) rather than prose so the LLM can reason more precisely about what to change.

---

### 5. Spec Coverage and Spec Inference

**Problem**: The airline specs (`airline_specs.py`) took significant manual effort. There is no path from a policy document to a set of formal specs; the spec DSL requires Z3/formal methods knowledge.

**Fixes**:
- **Policy-to-spec translation**: Add an LLM-assisted pipeline that reads a policy document and proposes `HappensBefore` / `Constraint` / `ValueFlows` specs in the DSL. Human review confirms each spec.
- **Spec templates**: Build a library of common patterns (authorization check before action, balance cannot exceed limit, result must derive from query input) that can be instantiated for a new domain with minimal customization.
- **Coverage metric**: Implement a "spec coverage" measure — what fraction of transitions are constrained by at least one spec? Surface this as a warning when coverage is low.

---

### 6. Test Infrastructure

**Problem**: Only 2 test files. The plan verification test (`test_plan_verification.py`) requires the full airline domain setup, making it slow and brittle. No CI runs these automatically.

**Fixes**:
- Add GitHub Actions workflow that runs `pytest tests/` on every push and PR.
- Extract fast unit tests for each compiler/verifier module (expr_parser, dsl_parser, z3_types, progress). These should run in <5s total and not require any LLM calls.
- Add golden-file tests for the DSL parser: input plan string → expected Z3 AST structure, to catch regressions when the parser changes.
- Separate slow integration tests (full plan verification, LLM-dependent) into a `tests/integration/` folder with a `--slow` pytest mark.

---

### 7. Multi-Domain Generalization

**Problem**: Everything is airline. It is unknown how much friction there is to apply Soteria to a new domain.

**Fix**: Add one non-airline domain (e.g., e-commerce order management, or a code review workflow) with:
- Tool registry + Pydantic data models
- At least one plan verified against at least one safety spec
- Benchmark against a no-guardrail baseline

This will reveal which parts of the framework are truly domain-agnostic vs. accidentally airline-specific.

---

### 8. Developer Experience and Tooling

**Problem**: There is no interactive path from "I have a task" to "I have a verified, running plan" without deep knowledge of the framework internals.

**Fixes**:
- **Plan debugger**: A CLI that takes a `.plan` file and a concrete initial state and simulates step-by-step execution, printing which guards are enabled/disabled at each state and why.
- **Verification report**: `verify_plan.py` currently prints pass/fail per check. Add a structured JSON output mode useful for programmatic consumption (CI, dashboards).
- **Plan visualization**: Wire `visualize.py` into `verify_plan.py` to output a Mermaid or Graphviz state diagram alongside verification results.
- **Error message quality**: When Z3 returns `unsat` for guard feasibility, the current diagnostic shows the raw Z3 formula. Translate this back to the DSL source expression so users understand which guard expression is the problem.

---

### 9. Formal Completeness: Specify What Is Guaranteed

**Problem**: It is not documented precisely what the framework guarantees end-to-end. Users (and reviewers) cannot easily distinguish "the verifier proved X" from "we believe X because the tests pass."

**Fix**: Write a one-page formal statement of the system's guarantees:
- What properties are *statically* guaranteed (before execution)?
- What properties are *dynamically* enforced (during execution)?
- What is *explicitly out of scope* (tool implementation correctness, LLM free-text steps)?

This also surfaces where the theoretical story needs strengthening (e.g., the gap in Rule 1).

---

## Priority Order

| Priority | Item | Status | Effort | Impact |
|---|---|---|---|---|
| 1 | CI/CD + fast unit tests | **Done** | Low | High (catches regressions immediately) |
| 2 | Structured plan generation (JSON intermediary) | **In progress (PR #1)** | Medium | High (reduces planner retries) |
| 3 | Expression-level error localization | **In progress (PR #1)** | Low | High (better retry signal) |
| 4 | Modular verification (sub-plan contracts) | Not started | Medium | High (scalability, enables large plans) |
| 5 | Second domain benchmark | Not started | Medium | High (proves generality) |
| 6 | Spec templates + coverage metric | Not started | Medium | Medium (lowers barrier to new domains) |
| 7 | Plan debugger CLI | Not started | Low | Medium (dev experience) |
| 8 | Policy-to-spec LLM pipeline | Not started | High | Medium (makes specs accessible) |
| 9 | Runtime monitoring for LLM steps | Not started | High | High (closes formal gap) |
| 10 | Formal guarantees document | Not started | Low | Medium (research credibility) |
