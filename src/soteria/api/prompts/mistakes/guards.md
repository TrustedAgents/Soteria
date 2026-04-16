# Guard Feasibility Mistakes

These errors occur when guards are contradictory or redundant, making states unreachable.

## Guards must be exhaustive

Every state must handle all possible cases:

```python
# WRONG — what if x == 0?
@state
def decide():
    if x > 0:
        goto(positive)
    if x < 0:           # separate if, not elif!
        goto(negative)

# RIGHT — use elif/else chain
@state
def decide():
    if x > 0:
        goto(positive)
    elif x < 0:
        goto(negative)
    else:
        goto(zero)
```

## Don't add guards that contradict llm_eval ensures

If `llm_eval` ensures `x != ''`, downstream guards checking `x == ''` are unreachable:

```python
# WRONG — else branch is unreachable after ensures guarantees chosen != ''
@state
def select():
    chosen: str = llm_eval(
        infer(items),
        hint='Pick an item',
        ensures="chosen != ''"
    )
    goto(use_chosen)

@state
def use_chosen():
    if chosen != '':
        result = call(do_something, chosen)
        goto(done)
    else:                        # UNREACHABLE
        goto(error)

# RIGHT — trust the ensures, use unconditional transition
@state
def use_chosen():
    result = call(do_something, chosen)   # Unconditional
    goto(done)
```

## Don't duplicate guard logic across states

```python
# WRONG — checking same condition twice
@state
def check_a():
    if eligible:
        goto(check_b)
    else:
        goto(not_eligible)

@state
def check_b():
    if eligible:          # redundant
        result = call(process)
        goto(done)

# RIGHT — trust the path condition
@state
def check_b():
    result = call(process)         # Only reachable if eligible was true
    goto(done)
```
