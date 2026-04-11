# Status

## 2026-04-11: TimeTravel — Runtime Rewind for PGAS Execution

**Branch:** `feat/json-plan-generation`

### Problem
Task 8 failed with "Not enough seats on flight HAT139" — the executor was stuck at the same plan state, unable to go back and pick a different flight. The plan's `llm_eval` ensures clause could not check seat availability because Z3 can't handle the nested `seq_all(seq_any(...))` formula over `DirectFlight.available_seats` (a dict field on a complex datatype).

### Solution
Implemented TimeTravel: a two-tier runtime recovery mechanism for under-specified plans.

- **Tier 1 — Rewind**: On repeated runtime errors (5x), restore a previous state snapshot. READs and LLM-Evals are re-executed (fresh data, different choices). Completed WRITEs are replayed from cache. A failure summary tells the LLM what it tried and why it failed.
- **Tier 2 — Incremental Replan**: When rewinds are exhausted, feed the runtime failure back to the planner to generate a new plan for only the remaining sub-goals. Completed actions are treated as given facts.

### Key design decisions
- **Rewind safety via static value flow**: A state S is safe to rewind to iff no output of S's transitions flows to the input of an already-executed WRITE downstream. Precomputed once per plan.
- **Effective trace**: `effective_trace()` resolves cached WRITE events and strips REWIND events, producing a clean trace indistinguishable from a non-rewound execution.
- **`ToolDef.mutates_state`**: Tools are classified as READ/WRITE. The airline benchmark auto-reads tau2's `MUTATES_STATE_ATTR`.

### Files changed
| File | Change |
|------|--------|
| `src/soteria/utils/schemas.py` | Added `mutates_state: bool` to `ToolDef` |
| `src/soteria/utils/registry.py` | Threaded `mutates_state` through registration; added `write_actions` property |
| `src/soteria/system.py` | Added `Rule.REWIND`, `cached_from` on `TraceEvent`, `Snapshot` dataclass, `effective_trace()` |
| `src/soteria/api/agent.py` | TimeTravel implementation: precomputed value-flow safety, snapshot/rewind/replan logic, WRITE caching |
| `benchmarks/tau2-bench/tools.py` | Reads tau2 `MUTATES_STATE_ATTR` for each tool |
| `benchmarks/tau2-bench/run_experiments.py` | Added `--time_travel`, `--max_rewinds`, `--max_replans` CLI flags |
| `tests/test_time_travel.py` | 14 unit tests + 1 API integration test (skipped by default) |
| `CLAUDE.md` | Documented design decision #21 (TimeTravel) |

### Usage
```bash
# Enable TimeTravel in benchmark execution
python run_experiments.py --domain airline --model openai/gpt-4o --execute --time_travel

# Customize limits
python run_experiments.py --domain airline --model openai/gpt-4o --execute --time_travel --max_rewinds 5 --max_replans 2
```

### Tests
```bash
python -m pytest tests/test_time_travel.py -v           # unit tests (no API needed)
python -m pytest tests/ -v                               # all tests (269 pass, 1 skipped)
```

### Status
Feature complete. Disabled by default (`enable_time_travel=False`). Awaiting benchmark evaluation with `--time_travel` to measure impact on utility.
