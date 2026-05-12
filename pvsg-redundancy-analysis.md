# Redundancy Analysis: Conversational Agent Tool Calls

## Findings

From the 4 completed tasks in the checkpoint:

| Task | Real Tool Calls | Unique | Redundant | Golden | Pattern |
|------|----------------|--------|-----------|--------|---------|
| 0 | 9 | 4 | 5 (56%) | 0 | cancel_flight sub-plan invoked twice |
| 1 | 10 | 5 | 5 (50%) | 2 | foreach fetches ALL reservations + sub-plan re-fetches |
| 2 | 2 | 2 | 0 | 4 | Clean — simple lookup |
| 3 | 2 | 2 | 0 | 2 | Clean — simple lookup |

**Tasks 0 and 1 have 50%+ redundant tool calls.** Both pass utility (the golden actions are a subset of what was done), so the redundancy doesn't cause failures — it just wastes tokens and API calls.

## Root Causes

### Cause 1: Sub-plan re-fetching (Task 0 and 1)

The `cancel_flight` sub-plan always starts with `get_reservation_details(reservation_id)` — it's the first state in the verified plan. When the parent plan already fetched the reservation (via a prior sub-goal or foreach), the sub-plan re-fetches it.

**Task 0 trace:**
```
Sub-goal 1: invoke cancel_flight → [get_resv, check_no_flown, hours_diff, check_no_cancelled, cancel]
Sub-goal 2: invoke cancel_flight → [get_resv, check_no_flown, hours_diff, check_no_cancelled, cancel]
```

The second invocation repeats the entire prerequisite chain. The `_enrich_task` prompt says "Already-executed actions (do not re-execute)", but the planner generates a plan that invokes the pre-compiled `cancel_flight` sub-plan which includes `get_reservation_details` as its first state — the planner can't skip steps inside a sub-plan.

**Task 1 trace:**
```
get_user_details → foreach(get_reservation_details, user.reservations) [5 calls]
→ llm_eval(select reservation) → invoke cancel_flight
  → [get_reservation_details (6th!), check_no_flown, hours_diff, check_no_cancelled, cancel]
```

The foreach fetches all 5 reservations, then the cancel sub-plan fetches the target reservation again (6th call).

### Cause 2: foreach fetches everything (Task 1)

The planner generates `foreach(rid, user.reservations, do=get_reservation_details(rid))` to fetch ALL reservations, then uses `llm_eval` to select the target. But the user specified `reservation_id: Q69X3R` directly — only one `get_reservation_details` was needed.

The golden actions confirm this: only `get_user_details` + `get_reservation_details(Q69X3R)` were expected, not all 5.

## Proposed Fixes

### Fix 1: Teach the planner to skip sub-plan steps when data is in context

**Where:** `_enrich_task` in `conversational.py:911`

The prompt already says "do not re-execute" past actions, but the planner can't skip steps inside a pre-compiled sub-plan. There are two options:

**Option A (prompt-level):** Add to the planner prompt:
```
When invoking a sub-plan (e.g., cancel_flight), the sub-plan will call
get_reservation_details internally even if you already have that data.
This is expected — the sub-plan is a verified safety unit. Do NOT add
redundant lookup steps before invoking the sub-plan.
```

This tells the planner not to add its own `get_reservation_details` before invoking `cancel_flight` — the sub-plan handles it.

**Option B (system-level):** In the PGAS runtime, when a sub-plan transition calls a tool whose result is already in the execution context with matching arguments, skip the call and use the cached result. This would require matching `(action, args)` against the accumulated trace.

Option A is simpler and addresses the prompt-level issue. Option B is more robust but changes the PGAS runtime.

### Fix 2: Teach the planner to avoid unnecessary foreach when the target is known

**Where:** Planner prompt / `_enrich_task`

When the user provides a specific `reservation_id`, the planner should fetch only that reservation — not foreach over all of the user's reservations. Add to the enriched task context:

```
When the user provides a specific reservation_id or entity ID, fetch
that entity directly. Do NOT iterate over all user reservations/orders
to find it — call get_reservation_details with the specific ID.
```

### Fix 3: PVSG executor should skip tool calls when result is already in context

**Where:** `_step_until_yield_pvsg` / `PVSGAgentLoop.run()`

Before executing a tool call, check if the same `(action, args)` was already executed in the current sub-goal's trace. If so, feed the cached result back as feedback:

```python
# Before executing the tool
cache_key = (action, tuple(sorted(named_args.items())))
if cache_key in executed_cache:
    cached_result = executed_cache[cache_key]
    feedback = f"[CACHED] {action} was already called with these args. Result: {cached_result}"
    # Still mark done, update context, but don't re-execute
    continue
```

This is cheap and prevents the executor from re-calling tools it already called in the same sub-goal. It doesn't prevent cross-sub-goal redundancy (which is the sub-plan re-fetch issue).

### Fix 4: Add "skip if in context" hint to PVSG worklist steps

**Where:** `render_plan_and_context` / `render_plan_guidance`

When rendering a worklist step whose result is already in the execution context, mark it:

```
#1. [SKIP — result in context] get_reservation_details(reservation_id)
    get_reservation_details_result already available
```

This tells the PVSG executor to skip the step. Combined with the `[NEXT]` tag, the executor would see:

```
#1. [SKIP] get_reservation_details(reservation_id)  — already in context
#2. [NEXT] check_no_flown(flights=reservation.flights)
```

### Fix 5: Planner system prompt should discourage foreach when a direct ID is available

**Where:** `src/soteria/api/prompts/plan_syntax.md` or planner instructions

Add guidance:
```
EFFICIENCY: When the user provides a specific ID (reservation_id, user_id),
call the lookup tool directly with that ID. Use for_each ONLY when you need
to process ALL items in a collection (e.g., cancel ALL reservations matching
a criteria). Do not use for_each to find a single known entity.
```

## Priority

1. **Fix 5** (planner prompt — discourage unnecessary foreach) — directly reduces Task 1's 5 redundant calls to 0
2. **Fix 4** (PVSG worklist skip hint) — prevents PVSG executor from re-fetching known data
3. **Fix 1A** (planner prompt — sub-plan awareness) — prevents planner from adding redundant lookups before sub-plan invocations
4. **Fix 3** (execution-level cache) — safety net for any remaining redundancy
5. **Fix 2** (enrich_task prompt) — reinforces Fix 5 at the task level
