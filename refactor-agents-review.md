# Code Review: `refactor/agents` Branch (v3)

**Reviewer:** Claude Opus 4.6  
**Date:** 2025-04-25  
**Scope:** New `src/soteria/agents/` module, changes to `system.py`, `registry.py`, `run_conv_baselines.py`

---

## Summary

This refactor introduces a new LiteLLM-based agent framework (`soteria.agents`) to replace the DSPy-based `soteria.api` layer. The architecture — Orchestrator → Planner + Executor + Guardrail — is clean and well-separated. The `PGASGuardrail` properly delegates to a real PGAS instance for guard evaluation, state updates, and auto-fire transitions rather than reimplementing FSM semantics.

All critical and high-severity issues from v1/v2 reviews have been addressed. The remaining issues are medium/low severity, focused on edge cases and robustness.

### Fixes confirmed since v2

- **Auto-fire (previously the top remaining issue):** `_auto_fire()` now handles `llm_eval`, `foreach`, and noop routing states in `before_step` (lines 245-326). Delegates to real PGAS methods (`_execute_llm_eval`, `_execute_foreach`) and handles noop chains with proper `_apply_update` + trace recording.
- **`on_tool_result` arg ordering:** Now uses `tool_def.parameters` for positional arg ordering (lines 361-365), consistent with `_execute_tool`.
- **`eval_z3` exception logging:** Now logs warnings on failure (line 382).
- **LLMJudgeGuardrail error handling:** Now catches exceptions with fail-open behavior (lines 694-696).
- **`llm_eval_tool_fn` docstring:** Updated to document `last_error` kwarg with full signature (system.py:252-259).

---

## Remaining Issues

### MEDIUM: `_auto_fire` for-else control flow may skip foreach when llm_eval fires

**File:** `src/soteria/agents/guardrails.py:264-326`

The auto-fire loop uses Python `for...else` chaining: `for t in transitions (llm_eval check): ... else: for t in transitions (foreach check): ... else: (noop check)`. This is correct — the `else` clause runs only when the inner `for` loop completes without `break`, meaning no llm_eval/foreach was found or fired.

However, a subtle issue: the outer `for _ in range(max_auto)` loop only `continue`s explicitly in the noop branch (line 324). After firing an llm_eval (line 276 `break`) or foreach (line 291 `break`), control falls out of the entire `for...else...else` block and **hits line 326 `return`** — exiting the auto-fire loop after a single llm_eval or foreach.

This means chained auto-fire states (e.g., `llm_eval → noop → llm_eval`) stop after the first auto-fire. The second `llm_eval` won't fire until the next `before_step` call, which requires a full orchestrator round-trip (executor step + tool execution). This is functionally correct (the executor will see zero enabled tools and produce text, which completes execution prematurely) — wait, no: after the first auto-fire, `before_step` returns, the orchestrator calls the executor, and on the next iteration `before_step` is called again, which re-enters `_auto_fire` and fires the next auto-fire transition. So this works correctly for the orchestrator loop case.

**Actually, the issue is the inverse:** the `return` at line 326 is inside the `else` block of the foreach `for` loop (it's the "no auto-fire possible" exit). After a llm_eval `break` at line 276, the `else` block of the outer `for` doesn't execute, so control falls to... let me re-read the indentation.

Looking more carefully at the structure:

```python
for _ in range(max_auto):               # L254
    for t in ...:  # llm_eval check      # L264
        if ...: break                    # L276
    else:                                # L277 — runs if no llm_eval fired
        for t in ...:  # foreach check   # L279
            if ...: break                # L291
        else:                            # L292 — runs if no foreach fired
            # noop check                 # L293-326
            if noop: continue            # L324 — goes to L254
            return                       # L326 — no auto-fire possible
```

After `break` at L276 (llm_eval fired), control skips the `else` at L277 entirely, falls through to the **end of the `for _ in range(max_auto)` body**, and naturally loops back to L254 for the next iteration. This is correct — chained auto-fires work.

**Verdict: No bug here.** The control flow is correct, just dense. A comment clarifying the for-else chain structure would help readability.

---

### MEDIUM: `_auto_fire` — `_execute_llm_eval` can make LLM calls synchronously

**File:** `src/soteria/agents/guardrails.py:266`

`gs.pgas._execute_llm_eval(t, sigma, gs.config)` is called inside `before_step`, which is called inside the orchestrator's main loop. This is a synchronous LLM call (via `llm_eval_tool_fn` or DSPy) happening **before** the executor gets to act. This is correct behavior (matches PGAS Phase 0), but callers should be aware that `before_step` may take significant time if multiple `llm_eval` transitions chain. The `max_auto=20` limit bounds the total number of auto-fires, but there's no timeout for individual LLM calls within that budget.

---

### MEDIUM: `_auto_fire` noop uses module-level `_apply_update` with 6 args

**File:** `src/soteria/agents/guardrails.py:302-305`

```python
new_sigma = _apply_update(
    sigma, t.update, None, 0, typing_ctx,
    self._tool_registry.nominal_pyty_ctx,
)
```

This calls the module-level `_apply_update` function from `system.py` (not a PGAS method). The function signature is `(sigma, update, contract, result, z3ty_ctx, pyty_ctx)`. Passing `contract=None` and `result=0` is correct for noop (no tool was called). However, if a noop transition's update expression references `$__result__`, the substitution will use `0` as the result value — likely wrong. In practice, noop transitions shouldn't reference `$__result__`, but there's no validation of this.

---

### MEDIUM: `on_tool_result` — `eval_z3` fallback only handles `$__result__`

**File:** `src/soteria/agents/guardrails.py:381-384`

```python
except Exception as exc:
    logger.warning(f"[PGASGuardrail] eval_z3 failed for {var_name}: {exc}")
    if var_name == "$__result__":
        new_sigma[var_name] = result
```

For non-`$__result__` variables, the exception is logged but the variable retains its old value from `dict(sigma)` (line 374). This is a reasonable fallback (stale is better than crash), but the guard evaluation at the next `before_step` may produce incorrect results if the stale variable is referenced in a guard. Consider adding `gs.error` or a warning flag so the orchestrator can surface this to the user.

---

### MEDIUM: Unbounded executor message history

**File:** `src/soteria/agents/orchestrator.py`

Each orchestrator iteration appends ~4 messages to executor state (plan context, optional system feedback, assistant response, tool result). With `max_steps=50`, that's ~200 messages including repeated plan context strings. Unlike the planner (which uses `max_history=1`), the executor has no history trimming. For long executions, this will hit context window limits and increase costs.

---

### LOW: `_auto_fire` imports at call time

**File:** `src/soteria/agents/guardrails.py:252`

```python
from soteria.system import Halt, _eval_guard, _apply_update, _transition_provenance, TraceEvent, Rule, PlanID
```

This imports 7 symbols from `system.py` on every `_auto_fire` call (which runs on every `before_step`). Python caches module imports, so this is cheap after the first call. But it's importing private symbols (`_eval_guard`, `_apply_update`, `_transition_provenance`) — if these are ever renamed or refactored, this will break silently at import time rather than at module load time. Consider moving these imports to the top of the file or to `__init__`.

---

### LOW: `_resolve_type_str` uses `exec()` with full builtins

**File:** `src/soteria/agents/llm.py:185-204`

`exec(compile(code, "<type_resolve>", "exec"), ns)` with no sandboxing. The `type_str` comes from plan DSL (trusted), but this is a code injection surface if ever exposed to untrusted input.

---

### LOW: `common_mistakes.md` references legacy brace-DSL syntax

**File:** `src/soteria/agents/prompts/common_mistakes.md`

Several entries reference the legacy brace-DSL syntax rather than Python syntax. The `mistakes_summary.md` (which the planner actually loads) appears correct, but `common_mistakes.md` is stale.

---

### LOW: History trimming can orphan `ToolMessage`s

**File:** `src/soteria/agents/base.py:153-186`

If a trim boundary falls between an `AssistantMessage` (with tool calls) and its corresponding `ToolMessage`, the remaining messages start with orphaned `ToolMessage`s. Some LLM providers (OpenAI) reject histories where a `ToolMessage` lacks a preceding `AssistantMessage` with a matching `tool_call_id`.

---

### LOW: `_ensure_type_registered` exception handling

**File:** `src/soteria/utils/registry.py:~270`

Catches `(TypeError, ValueError)` but rare edge cases (`AttributeError` from malformed type annotations, `RecursionError` from circular types) could propagate. The outer `except Exception` in `openai_schemas` provides a safety net, but logging there swallows exception details. Consider:

```python
except Exception as exc:
    logger.warning(f"Failed to build OpenAI schema for tool '{name}': {exc}")
```

---

## Prompt Engineering Assessment

### Strengths

- **Plan syntax reference** (`agents/prompts/plan_syntax.md`): Comprehensive with examples, type tables, and solver performance notes.
- **Error feedback pipeline** (`planner.py:_format_parse_error`): Batch errors are detected, category-specific fix guidance with WRONG/RIGHT examples is applied, deduplication prevents noise. Well-designed for retry loops.
- **PVSG instructions template** (`guardrails.py:PVSG_INSTRUCTIONS_TEMPLATE`): Rich prompt with clear sections for objective, policy, and spec guard behavior. Now correctly receives `task_objective`.
- **`make_llm_eval_tool_fn` retry feedback** (`llm.py:364-365`): `last_error` is appended with clear formatting.
- **`_build_plan_context`** (`guardrails.py:413-460`): Shows current state, variables with values, available actions with argument patterns, resolved values, and guards. Gives the executor good context for decision-making.

### Remaining Weaknesses

- **PGAS executor prompt** (`executor.py:47-62`): Sparse compared to PVSG. No guidance on what to do at accepting states (where the guardrail may return zero tools). No policy context. Consider adding: "If no actions are available, respond with a text summary — the task may be complete."
- **Task-type detection** (`planner.py:50-98`): Fragile substring matching without word boundaries. "unchanged" triggers "modification"; "recheck" triggers "inquiry". The `[:2]` limit caps damage but can produce contradictory guidance.
- **Planner history** (`_MAX_HISTORY_ENTRIES = 1`): On retry, the LLM never sees its previous attempt — only error feedback. Consider bumping to 2 for retry cycles.

---

## Infinite Loop / Runaway Risk Assessment

All loops are properly bounded:

| Loop | Bound | Default |
|------|-------|---------|
| Main execution | `max_steps` | 50 |
| Planner retries | `planner_retries` | 8 |
| Liveness recovery | `recovery_budget` | 5 |
| Guardrail retries | `max_retries` | 3 |
| Auto-fire | `max_auto` | 20 |

**No unbounded loops exist.** The `max_auto=20` limit on auto-fire is sufficient for any reasonable plan (most have ≤5 chained auto-fire states).

One edge case: liveness recovery doesn't check `max_steps`, so total steps can exceed the intended budget by up to `recovery_budget`. This is minor and arguably intentional.

---

## `run_conv_baselines.py` Changes

Clean simplification: DSPy-based `_agent_generate` replaced with tau2's native `generate()`. Removes ~40 lines of prompt construction and text parsing. Minor gap: usage extraction only checks `prompt_tokens`/`completion_tokens`, missing providers that use `input_tokens`/`output_tokens`.

---

## `registry.py` Changes

Well-designed: lazy computation with cache invalidation on `register()`, Pydantic-based schema generation from `inspect.signature`, `*args`/`**kwargs` filtering, auto-registration of unseen types. Clean implementation.

---

## `system.py` Changes

Three changes, all well-integrated:
1. **`llm_eval_tool_fn` field** with full docstring including `last_error` kwarg.
2. **Sub-plan inheritance** of all four fields.
3. **Priority chain** `tool_fn > eval_fn > DSPy` with `last_error` propagation.

---

## Overall Assessment

The refactor is in good shape. The architecture is clean, the delegation to real PGAS for FSM semantics is the right design, and the auto-fire implementation correctly handles the three non-executor transition types. The remaining issues are robustness and polish — no blocking bugs for the common execution paths (pure tool-call plans, PVSG mode, LLM judge mode). The main area to watch is plans with chained `llm_eval` or `foreach` transitions where the auto-fire loop's interaction with executor message history growth could become expensive.
