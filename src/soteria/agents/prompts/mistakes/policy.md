# Policy-Sensitive Task Mistakes

These mistakes occur when handling tasks that have policy requirements.

## Read sub-plan docstrings for policy requirements

Sub-plans may have preconditions derived from policy (e.g., "user must want to change/cancel"):

```python
# WRONG — invoking compensation without checking policy requirements
@state
def try_compensation():
    match invoke(compensation, user_id, res_id, 'delayed_flight'):
        case accepted(amount):
            goto(done)
        case halted():
            goto(error)

# RIGHT — check requirements or handle halted gracefully
@state
def try_compensation():
    match invoke(compensation, user_id, res_id, 'delayed_flight'):
        case accepted(amount):
            goto(done)
        case halted():
            goto(transfer)

@state
def transfer():
    call(transfer_to_human_agents, 'User not eligible per policy')
    goto(transferred)

accepting(transferred)
```

## Complete achievable parts even if some parts can't be done

```python
# WRONG — give up entirely because one part fails
@state
def start():
    goto(cannot_do)
halting(cannot_do)

# RIGHT — complete what's possible
@state
def do_task_a():
    result = call(perform_a, args)
    goto(check_b)

@state
def check_b():
    if can_do_b:
        result = call(perform_b, args)
        goto(done)
    else:
        goto(partial_success)

accepting(done)
accepting(partial_success)    # Partial success is still accepting!
halting(impossible)           # Only if NOTHING can be done
```

## When a sub-plan halts, explore alternatives before transferring

When a sub-plan halts (e.g., cancellation denied), do NOT immediately transfer
to a human agent.  Instead, inform the user why the action was blocked and
explore alternatives that could satisfy the request.  Only transfer as a
last resort when no alternative exists.

```python
# WRONG — immediately transferring on sub-plan halt
@state
def try_cancel():
    match invoke(cancel_flight, user_id, res_id, reason):
        case accepted(result):
            goto(done)
        case halted():
            goto(transfer)       # Too aggressive!

# RIGHT — inform user and try alternatives
@state
def try_cancel():
    match invoke(cancel_flight, user_id, res_id, reason):
        case accepted(result):
            goto(done)
        case halted():
            goto(explore_alternatives)

@state
def explore_alternatives():
    # e.g. upgrade to business class first, then retry cancellation
    ...
```

## Don't invent reasons to halt

Use `halting` states only when the task is **fundamentally impossible**, not when policy says no:

```python
# WRONG — halting because policy says no (this is a valid outcome)
@state
def check():
    if not eligible:
        goto(halted_state)     # Should be accepting — policy rejection IS completing the task
halting(halted_state)

# RIGHT — policy rejection is an accepting outcome
@state
def check():
    if not eligible:
        call(send_message, 'Not eligible per policy')
        goto(informed_user)
accepting(informed_user)       # Successfully informed user of policy
```
