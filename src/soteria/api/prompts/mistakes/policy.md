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

## Transfer to human for policy-blocked requests

When policy prevents an action, transfer to a human agent rather than silently failing:

```python
@state
def check_policy():
    if policy_allows:
        result = call(perform_action, args)
        goto(done)
    else:
        call(transfer_to_human_agents, 'Action blocked by policy')
        goto(transferred)

accepting(done)
accepting(transferred)        # Transfer is a valid outcome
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
