# Variable and Data Flow Mistakes

These errors occur when variables are used incorrectly in the plan.

## Initialize loop counters and accumulators in the plan header

Variables used in guards before any assignment must be initialized in the inputs section:

```python
# WRONG — mat_index used in guard but never initialized
def main():
    @state
    def read_next():
        if mat_index < len(material_paths):  # mat_index undefined!
            content = call(read_file, material_paths[mat_index])
            mat_index = mat_index + 1
            goto(read_next)
        else:
            goto(done)

# RIGHT — initialize in plan header
def main():
    mat_index: int = 0                       # Initialize counter
    material_paths: list[str] = []           # Initialize list with type
    
    @state
    def read_next():
        if mat_index < len(material_paths):
            content = call(read_file, material_paths[mat_index])
            mat_index = mat_index + 1
            goto(read_next)
        else:
            goto(done)
```

## Updates are **parallel** — no sequential dependencies in same transition

All update RHS expressions see *pre-update* values. You cannot use a variable that was just assigned in the same branch:

```python
# WRONG — y tries to use the new value of x, but sees the OLD value
@state
def compute():
    res = call(fetch, id)
    x = res.field1
    y = x + 1                # x still has its OLD value here, not res.field1!
    goto(next)

# RIGHT — split into separate states
@state
def compute():
    res = call(fetch, id)
    x = res.field1
    goto(use_x)

@state
def use_x():
    y = x + 1                # Now x has the value from the previous state
    goto(next)
```

## Result alias works for field access in same branch

When you capture a call result, you can access its fields in the same branch because references to the alias are rewritten to `$__result__`:

```python
# This IS correct — res.field1 becomes $__result__.field1 internally
@state
def lookup():
    res = call(get_reservation, id)
    x = res.field1           # OK — rewritten to $__result__.field1
    y = res.field2           # OK — rewritten to $__result__.field2
    goto(next)
```

But you CANNOT use `x` to compute `y` in the same branch (parallel updates).

## Variable must be defined before use in guards

Guards can only reference variables that are assigned on ALL incoming paths:

```python
# WRONG — result only assigned on one path
@state
def try_action():
    match invoke(sub_plan, args):
        case accepted(r):
            result = r
            goto(check)
        case halted():
            goto(check)      # result NOT assigned here!

@state
def check():
    if result == True:       # UNDEFINED on halted path!
        goto(done)

# RIGHT (Option 1) — assign on both paths
@state
def try_action():
    match invoke(sub_plan, args):
        case accepted(r):
            result = r
            goto(check)
        case halted():
            result = False   # Explicit default
            goto(check)

# RIGHT (Option 2) — use separate states per outcome
@state
def try_action():
    match invoke(sub_plan, args):
        case accepted(r):
            goto(handle_success)
        case halted():
            goto(handle_failure)
```

## Don't reference $__result__ directly

Use the result alias pattern instead:

```python
# WRONG — $__result__ is an internal detail
@state
def lookup():
    result = call(get_data, id)
    x = result.field
    # This is fine — result is the call's return value
    goto(next)
```

## Each @state function starts fresh

Variables assigned in one state are available in downstream states (via the state machine's type propagation), but the `goto()` boundary matters:

```python
# After goto, you're in a new state — variables from the previous state are available
@state
def step1():
    x = call(fetch, id)
    goto(step2)

@state
def step2():
    # x is available here (propagated from step1)
    if x.active:
        goto(done)
    else:
        goto(error)
```
