# Review: Natural Language Worklist Fallback (Updated)

## Status of Previously Reported Issues

| Issue | Status |
|-------|--------|
| B1 — `Worklist(None)` crash | **Fixed** — `plan is None` branch sets `state.pvsg_worklist = None`, Worklist only built in `else` |
| B2 — `verify_plan_partial(None)` crash | **Fixed** — guarded with `if _pvsg_recovered and plan is not None` |
| B3 — `_last_result` undeclared | **Fixed** — declared as `_last_plan_result` on `AgentLoop` with proper reset in `reset()` |
| B4 — `check_ordering` crash on None | **N/A** — ordering enforcement not implemented (intentional; subsumed by spec monitoring) |
| N1 — Missing argument bindings | **Fixed** — `_nl_action_str` extracts args from `tdef.args` |
| N2 — Branch conditions dropped | **Fixed** — multi-transition states show branches with `guard_py` conditions |
| N3 — WARNING framing too negative | **Fixed** — "PLAN GUIDANCE (unverified): Follow these steps..." |
| N4 — Missing initial variable bindings | **Fixed** — shows `Initial values:` section from `pdef.initial_ctx` |
| N5 — State ordering by transition | **Fixed** — BFS from `initial_state` via `dst_map` |
| N6 — foreach detail missing | **Fixed** — shows `(for each elem in list: call action)` |

---

## New Issues

### R1. `plan_ctx` ternary has operator precedence bug — context may be omitted

`conversational.py:1484-1488`:

```python
plan_ctx = (
    (nl_worklist or "(no plan available)")
    + "\n\nExecution context:\n" + "\n".join(ctx_lines)
    if ctx_lines else (nl_worklist or "(no plan available)")
)
```

Python's ternary `X if C else Y` binds looser than `+`. This parses as:

```python
plan_ctx = (
    (nl_worklist_str + "\n\nExecution context:\n" + ctx_joined)
    if ctx_lines
    else (nl_worklist or "(no plan available)")
)
```

When `ctx_lines` is empty, the entire execution context section is omitted — that's correct. But when `ctx_lines` is non-empty, the concatenation works. So the logic is actually fine, just hard to read.

However: `ctx_lines` is `[f"  {k}: {v}" for k, v in ctx_values.items()]`. If `ctx_values` is empty (first step, no prior results), `ctx_lines` is `[]` (falsy) — so the context section is omitted. On subsequent steps after tool calls, `ctx_values` has entries and the context section is included. This is correct behavior.

**Issue:** The NL worklist itself is rebuilt from scratch only once (at `_init_pvsg` time) and never updated. Unlike the compiled worklist which marks steps DONE, the NL worklist is static text. After the executor completes step #1, the prompt still shows `#1` as a TODO. The executor must infer completion from the execution context.

**Improvement:** Either explicitly state this in the NL worklist preamble ("Steps shown below are not updated — check the execution context to see which are already done"), or build a lightweight step tracker that annotates steps as done based on action-name matching (similar to `Worklist.mark_done` but on the NL text).

### R2. NL context renders full `{v}` with no truncation — unbounded

```python
ctx_lines = [f"  {k}: {v}" for k, v in ctx_values.items()]
```

In the compiled path, `render_plan_and_context` uses context filtering (only referenced vars shown). In NL mode, ALL context entries are shown with full `str(v)`. After 5 tool calls with complex results, this can be 10K+ tokens.

**Improvement:** Apply the same `TaggedResult` wrapping and truncation that the compiled path uses. Or at minimum cap each value:

```python
ctx_lines = [f"  {k}: {str(v)[:500]}" for k, v in ctx_values.items()]
```

### R3. `_nl_action_str` args extraction — `"literal"` key gives DSL expression, not the value

From the real TransitionDef data:

```python
args=[{'literal': 'reservation.flights'}]
```

The `_nl_action_str` code at pvsg.py handles this:

```python
arg_parts.append(
    arg_def.get("var") or arg_def.get("field")
    or arg_def.get("literal") or str(arg_def)
)
```

For `{'literal': 'reservation.flights'}`, this produces `reservation.flights` via `arg_def.get("literal")`. The `"var"` and `"field"` checks fail first (not present), so `"literal"` is reached. This is correct — `reservation.flights` is exactly what the executor needs to see.

For `{'var': 'reservation_id'}`, the `"var"` key is found first, producing `reservation_id`. Also correct.

**No issue** — the arg extraction works for the real formats. The priority chain (`var` > `field` > `literal`) is the right order since `var` is a simple variable reference and `literal` may be a complex expression.

### R4. `pdef.initial_ctx` values have extra quotes

From the test output:

```python
Initial ctx: {'user_id': "'amelia_davis_8890'"}
```

The value is `"'amelia_davis_8890'"` — the string includes extra single quotes from the plan DSL. The NL worklist renders this as:

```
Initial values:
  user_id = "'amelia_davis_8890'"
```

The repr adds another layer of quoting. The executor sees `user_id = "'amelia_davis_8890'"` and may pass the value with wrong quoting.

**Improvement:** Strip DSL quoting before display:

```python
for var, val in pdef.initial_ctx.items():
    display_val = val.strip("'\"") if isinstance(val, str) else val
    lines.append(f"  {var} = {display_val!r}")
```

This produces `user_id = 'amelia_davis_8890'` — one clean layer of quoting.

### R5. BFS ordering doesn't visit accepting/halting states

The BFS traversal builds `state_order` from transitions:

```python
dst_map: dict[str, list[str]] = {}
for tdef in pdef.transitions:
    dst_map.setdefault(tdef.src, []).append(tdef.dst)
```

Accepting and halting states (`done`, `unauthorized`, `not_permitted`) appear as transition destinations but never as sources (they have no outgoing transitions). They're added to `state_order` via BFS when reached as destinations. But `state_transitions.get(src_state, [])` returns empty for them since they're never `tdef.src`. So they're visited but produce no output — which is correct (terminal states don't have steps).

No bug. Just confirming the logic handles terminals.

### R6. The NL worklist is never shown for plans that fail to PARSE (not just compile)

```python
try:
    pdefs = parse_plans_py(plan_str)
    pdef = pdefs.get("main") or next(iter(pdefs.values()))
except Exception:
    return "(could not parse plan)"
```

If the raw plan string has syntax errors (fails Python parsing), the function returns `"(could not parse plan)"`. The executor gets almost no guidance — just this stub plus the available tools list.

This is an acceptable fallback. The `_last_plan_result.plan_str` is the last attempt's raw output, which may be malformed. In this case, the executor operates as a no-plan agent with only spec guard protection. The alternative (showing the raw unparseable plan text to the executor) would likely confuse more than help.

### R7. NL mode doesn't show halting/accepting state names

The compiled worklist renderer shows `→ HALT` for transitions to halting states. The NL renderer shows `→ {tdef.dst}` which might be `→ unauthorized` or `→ not_permitted`. These state names are readable but don't signal "stop execution" as clearly.

**Minor improvement:** Check if `tdef.dst` is in `pdef.halting`:

```python
dst_label = tdef.dst
if dst_label in pdef.halting:
    dst_label = f"HALT ({dst_label})"
elif dst_label in pdef.accepting:
    dst_label = f"DONE ({dst_label})"
lines.append(f"    {cond}{action_str} → {dst_label}")
```

---

## Summary

| Item | Type | Impact |
|------|------|--------|
| R1 — NL worklist never updated (steps stay TODO) | Design gap | **Medium** — executor must infer completion from context |
| R2 — NL context untruncated | Token waste | **Medium** — unbounded growth |
| R4 — Initial values have extra DSL quoting | NL quality | **Low** — may cause wrong arg quoting |
| R7 — Terminal states not labeled HALT/DONE | NL quality | **Low** — state names are readable |
| R3 — Arg extraction | Verified correct | — |
| R5 — BFS terminal handling | Verified correct | — |
| R6 — Unparseable plan fallback | Acceptable | — |

The implementation is solid. All critical bugs from the prior round are fixed. The NL construction now includes argument bindings, branch conditions, initial values, foreach details, and BFS ordering — a substantial improvement over the first version. The two medium items (static worklist, untruncated context) are worth addressing but not blockers.
