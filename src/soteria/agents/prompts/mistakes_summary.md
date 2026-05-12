# Quick Reference: Common Mistakes

This is a minimal summary. Detailed guidance is provided when specific errors occur.

| Error | Fix |
|-------|-----|
| **"multiple actions in state"** | Split into separate states — each branch gets at most one `call`/`invoke`/`llm_eval`/`for_each` |
| **"call not allowed inside invoke halted"** | Move the `call` to a SEPARATE STATE; `case halted()` can only have updates and `goto` |
| "no success path" | Add at least one path to an `accepting()` state |
| "unreachable state" | Ensure all states connect to terminal states |
| "missing halted branch" | Add `case halted(): goto(X)` to `match invoke(...)` |
| "guard infeasible" | Remove redundant guards after llm_eval ensures |
| "precondition violation" | Add missing constraints to llm_eval ensures (e.g., `x != ''`) |
| "undefined variable" | Split states — updates are parallel, not sequential |
| "parse error" | Use Python syntax: `and`/`or`/`not`, single quotes, `==` for comparison |

## Critical Rules

1. **NO `call()` inside invoke branches** — `case halted(): goto(handle_failure)`, then make the call in a separate state
2. **llm_eval ensures must satisfy ALL downstream tool preconditions** — if a tool requires `x != ''`, add it to ensures
3. **`e in s` does NOT imply non-empty** — add explicit `!= ''` check
4. **Updates are parallel** — split states if you need sequential access to call results
5. **Always handle both `case accepted(...)` and `case halted()`** for invoke
6. **Don't add redundant guards** for conditions already guaranteed by llm_eval ensures

## WRONG vs RIGHT: Invoke Halted Pattern

```python
# WRONG — call inside halted branch
@state
def try_task():
    match invoke(sub_plan, args):
        case accepted(r):
            goto(done)
        case halted():
            call(transfer_to_human_agents, 'msg')  # ERROR! No call in match branches
            goto(error)

# RIGHT — call in separate state
@state
def try_task():
    match invoke(sub_plan, args):
        case accepted(r):
            goto(done)
        case halted():
            goto(handle_failure)        # Only goto!

@state
def handle_failure():
    call(transfer_to_human_agents, 'msg')  # Call here!
    goto(error)
```
