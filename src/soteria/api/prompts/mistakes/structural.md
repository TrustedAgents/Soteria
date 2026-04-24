# Structural Mistakes

These errors cause plans to be structurally invalid — dead ends, unreachable states, or no success paths.

## Statement ordering within a state branch

**Inside each branch, statements must follow this exact order:**
1. Tool call (`call`, `invoke`, `llm_eval`, `for_each`) — at most one, captured via assignment
2. Variable updates — any number, may reference the call result
3. `goto(state)` — exactly one, must be last

```python
# WRONG — assignment BEFORE call
@state
def write_log():
    log_message: str = '{"status": "done"}'  # assignment comes first - NOT ALLOWED
    call(filesystem_write_file, log_path, log_message)
    goto(done)

# RIGHT — inline the value into the call, or use a preceding state
@state
def write_log():
    call(filesystem_write_file, log_path, '{"status": "done"}')
    goto(done)

# ALSO RIGHT — compute the value in a prior state
@state
def prepare_log():
    log_message = '{"status": "done"}'
    goto(write_log)

@state
def write_log():
    call(filesystem_write_file, log_path, log_message)
    goto(done)
```

If you need to compute a value that feeds into a tool call's arguments, either:
- **Inline it**: pass the expression directly to `call()`
- **Hoist it**: compute the value in a preceding state, then use it in the call state

## Only halting states — no accepting states

Every plan must have at least one `accepting()` state reachable from the initial state:

```python
# WRONG — only halting states
def main():
    @state
    def start():
        goto(cannot_do)
    halting(cannot_do)

# RIGHT — add accepting states for achievable outcomes
def main():
    @state
    def do_task():
        result = call(perform, args)
        goto(done)
    accepting(done)
    halting(impossible)       # Only if nothing can be done
```

## Dead-end states (no outgoing transitions)

Every non-terminal state must have transitions leading to a terminal state:

```python
# WRONG — orphan_state has no transitions
@state
def start():
    x = call(foo)
    goto(orphan_state)

@state
def orphan_state():
    pass                      # Dead end!

# RIGHT — add goto to terminal state
@state
def orphan_state():
    goto(done)
accepting(done)
```

## State name typos

Make sure `goto()` targets match actual state names:

```python
# WRONG — typo in goto target
@state
def start():
    goto(proccess)           # typo! should be 'process'

@state
def process():
    ...
```

## Unreachable states

States not reachable from the initial state are a waste and may indicate a bug:

```python
# WRONG — 'backup' is never reached
@state
def start():
    goto(done)

@state
def backup():               # unreachable!
    result = call(do_backup)
    goto(done)

accepting(done)
```

## All branches must lead to terminal states

Every `if`/`elif`/`else` branch must eventually reach `accepting()` or `halting()`:

```python
# Check: can you trace a path from every branch to a terminal state?
@state
def decide():
    if x > 0:
        goto(process)        # process must eventually reach accepting/halting
    else:
        goto(handle_zero)    # handle_zero must too
```
