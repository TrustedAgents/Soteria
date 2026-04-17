# Sub-plan Invocation Mistakes

These errors occur when invoking sub-plans incorrectly.

## Missing invoke outcome branches

When a sub-plan has halting states, you MUST handle both outcomes:

```python
# WRONG — missing halted branch
@state
def try_cancel():
    match invoke(cancel_reservation, rid):
        case accepted(refund):
            goto(success)
    # halted case missing!

# RIGHT — both branches required
@state
def try_cancel():
    match invoke(cancel_reservation, rid):
        case accepted(refund):
            goto(success)
        case halted():
            goto(handle_failure)
```

## NO call/invoke inside match branches

Match case bodies can only contain variable updates and `goto()`:

```python
# WRONG — call inside halted branch
@state
def try_task():
    match invoke(sub_plan, args):
        case accepted(r):
            goto(done)
        case halted():
            call(transfer_to_human_agents, 'msg')  # ERROR!
            goto(error)

# RIGHT — call in separate state
@state
def try_task():
    match invoke(sub_plan, args):
        case accepted(r):
            goto(done)
        case halted():
            goto(handle_failure)

@state
def handle_failure():
    call(transfer_to_human_agents, 'msg')
    goto(error)
```

## Sub-plan must be listed in uses()

```python
# WRONG — forgot to declare dependency
def main():
    # missing: uses(cancel_reservation)

    @state
    def start():
        match invoke(cancel_reservation, rid):  # ERROR: not in uses
            ...

# RIGHT
def main():
    uses(cancel_reservation)

    @state
    def start():
        match invoke(cancel_reservation, rid):
            ...
```

## Output bindings must match sub-plan outputs

```python
# If cancel_reservation has Outputs(refund_amount=int):

# WRONG — too many bindings
@state
def try_cancel():
    match invoke(cancel_reservation, rid):
        case accepted(a, b):     # ERROR: sub-plan has 1 output, not 2
            goto(done)

# RIGHT — 1 binding for 1 output
@state
def try_cancel():
    match invoke(cancel_reservation, rid):
        case accepted(refund):
            amount = refund
            goto(done)
        case halted():
            goto(error)
```

## Halted branch variables

Variables assigned only in `case accepted(...)` are NOT available in `case halted()`:

```python
# Ensure variables are assigned on BOTH paths if used downstream
@state
def try_cancel():
    match invoke(cancel_reservation, rid):
        case accepted(refund):
            amount = refund
            goto(final)
        case halted():
            amount = 0          # Assign explicitly
            goto(final)

@state
def final():
    if amount > 0:              # Safe — assigned on both paths
        receipt = call(issue_refund, amount)
        goto(done)
    else:
        goto(no_refund)
```
