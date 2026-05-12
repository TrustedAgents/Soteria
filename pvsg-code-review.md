# PVSG Review: Worklist Ordering + Context Argument Tagging

## `check_ordering` — correctness

### Branch exclusion logic may over-block when branches lead to different terminal states

`pvsg.py:342-345`:
```python
if (step.branch_group is not None
        and target_step.branch_group is not None
        and step.branch_group == target_step.branch_group
        and step.id != target_step.id):
    continue
```

This skips same-branch-group alternatives (correct — mutually exclusive). But it only fires when **both** steps have the same non-None branch group. A step in branch group 1 and a target with `branch_group=None` won't be excluded. Example:

```
#1. get_reservation_details        (branch_group=None)
BRANCH:
  #2. check_no_flown               (branch_group=1)
  #3. transfer_to_human_agents     (branch_group=1)
#4. cancel_reservation             (branch_group=None, is_write=True)
```

If the executor takes the `transfer` branch (step 3 → halting state), step 2 remains TODO. Proposing step 4 (cancel) scans predecessors: step 2 is TODO, its `branch_group=1` vs target's `branch_group=None` → exclusion doesn't fire → step 2 is in `skipped` → **blocks cancel**. This is safe (over-restrictive, not unsound) — the plan wouldn't reach step 4 via the transfer branch anyway, so the block is correct in practice.

**Practical impact**: Low. In current airline plans, noop-guarded branches don't create worklist steps (filtered at line 131), so branch groups only appear for real tool-call alternatives at the same state. A proper fix needs plan-graph reachability analysis (which branch paths lead to which downstream steps) — beyond what the worklist captures today.

**Recommendation**: Document the limitation. No code change needed.

---

### Read ordering enforcement upstream of writes is the right trade-off

For the cancel plan (`get_reservation_details → check_no_flown → cancel_reservation`), if the executor proposes `check_no_flown` while `get_reservation_details` is still TODO, `check_ordering` blocks it because `cancel_reservation` (write) is downstream. This prevents the Task 41 failure pattern: the executor is forced to re-execute `get_reservation_details` and `check_no_flown` for the current reservation, even if data exists in context from a prior sub-goal.

---

## `make_tagged_result` — matching fragility

### `v == actual` fails across the JSON round-trip boundary

`pvsg.py:103`:
```python
if v is actual or v == actual:
```

When the executor passes `flights=[{...}, {...}]` (dicts from JSON) and the context entry's `.flights` is `[ReservationFlight(...), ...]` (Pydantic), `==` returns False — Pydantic objects don't equal raw dicts. So field-level references like `reservation.flights` won't resolve to context keys, and `args_display` falls back to `str(v)`.

The top-level match (`v == actual`) works for scalars and for cases where the executor passes the entire context entry value (e.g., `reservation_id="4XGCCM"` matching the string directly). It also works when `v is actual` (identity), which holds for local tool calls where the value is passed without serialization.

**For external tools** (all tools in tau2), arguments go through JSON round-trip: Pydantic → dict → JSON → dict. The identity check fails and the equality check fails across types. The fallback `str(v)` produces a long serialized string in the tag.

**Field-level matching won't help** for the same reason — `list[dict] == list[ReservationFlight]` is False regardless of nesting depth.

**Recommendation**: Accept the fallback for complex args, but add `_brief` truncation so the tag stays readable:

```python
args_display[k] = ctx_ref if ctx_ref else _brief(v)
```

Where `_brief` truncates to ~120 chars. The tag becomes:
```
[from check_no_flown(flights=[{'flight_number': 'HAT134', 'origin': 'SFO', ...}, ...])]
```

Not a context key reference, but the flight numbers are visible — enough for the executor to distinguish which reservation's flights were checked. The scalar args (`reservation_id="4XGCCM"`) still resolve to context keys correctly.

---

## `_brief` fallback is missing

`pvsg.py:108`:
```python
args_display[k] = ctx_ref if ctx_ref else str(v)
```

`str(v)` for a list of ReservationFlight dicts can be 500+ characters, making the tag line `[from check_no_flown(flights=[...500 chars...])]` unwieldy. Add:

```python
def _brief(val: Any, max_len: int = 120) -> str:
    s = repr(val) if isinstance(val, str) else str(val)
    return s if len(s) <= max_len else s[:max_len - 3] + "..."
```

---

## Recovery loop doesn't tag results

`pvsg.py:697`:
```python
execution_context[ctx_key] = result
```

The main execution loop (line 660-661) wraps results in `make_tagged_result`. The recovery loop stores raw `result`. If recovery succeeds and the executor continues, subsequent context displays show raw values without the `[from ...]` tag for recovery-produced entries.

**Fix**:
```python
tagged = make_tagged_result(result, action, na, execution_context)
execution_context[ctx_key] = tagged
```

---

## Summary

| Item | Type | Impact |
|------|------|--------|
| `_brief` fallback missing in `make_tagged_result` | Bug | **Medium** — tag line unbounded for complex args |
| Recovery loop doesn't tag results | Bug | **Low** — inconsistency in recovery path |
| Branch exclusion may over-block | Limitation | **Low** — safe direction, no current plan triggers it |
| Field-level matching fails across JSON round-trip | Limitation | **Low** — scalars still resolve; complex args show abbreviated values via `_brief` |

The worklist ordering enforcement is correct and directly prevents the Task 41 failure. The context tagging works well for scalar arguments (reservation IDs, user IDs) which are the critical identifiers for distinguishing entities. Complex arguments (flight lists) fall back to abbreviated display, which is sufficient.
