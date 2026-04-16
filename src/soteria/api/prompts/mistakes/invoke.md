# Sub-plan Invocation Mistakes

These errors occur when invoking sub-plans incorrectly.

## Missing invoke outcome branches

**Symptom**: Compilation error about missing `halted` branch

Every `invoke` MUST handle both outcomes:
```
invoke sub_plan(args) {
    accepted(result) => { goto success_state }
    halted => { goto failure_state }  # REQUIRED if sub-plan can halt
}
```

## Both accepted and halted branches required (invoke_outcome)

If the sub-plan has halting states, you MUST handle the halted case. Internally, invoke compiles to transitions with `__invoke__` prefix and an `invoke_outcome` field:
```
invoke process(id) {
    accepted(result) => { x = result  goto success }
    halted => { goto handle_failure }  # MANDATORY
}
```

The compiler generates TWO transitions from the same source state with the same `__invoke__X` action — one with `invoke_outcome: "accepted"`, one with `invoke_outcome: "halted"`. Missing either branch causes verification failure.

## No tool calls inside invoke branches

```
# WRONG
halted => { call log_error()  goto error }

# RIGHT — move call to separate state
halted => { goto log_and_error }
log_and_error {
    { call log_error()  goto error }
}
```

## Always check for reusable sub-plans

Before writing complex logic, check if a sub-plan exists for it. Sub-plans are pre-verified.

## Handle payment failures gracefully in halted branches

Sub-plans that involve payments (compensation, reservation updates) may halt due to:
- Gift card insufficient balance
- Credit card declined
- Certificate expired or already used
- Payment amount mismatch

**Always provide fallback logic in the halted branch**:
```
# WRONG — generic error handling
invoke compensation(user_id, res_id, reason) {
    accepted(amount) => { goto done }
    halted => { goto error }  # No recovery attempted
}

# RIGHT — provide recovery or partial success path
invoke compensation(user_id, res_id, reason) {
    accepted(amount) => {
        comp_applied = true
        goto done
    }
    halted => {
        comp_applied = false
        goto try_alternative_or_notify
    }
}
try_alternative_or_notify {
    # Option 1: Try alternative payment method
    # Option 2: Notify user and proceed without compensation
    # Option 3: Transfer to human with full context
    { call send_message('Unable to process compensation. A representative will follow up.')
      goto partial_success }
}
accepting partial_success  # Task completed despite compensation failure
```

## Assign consistent variables across both branches

When using invoke results in later guards, ensure BOTH branches assign the variable:
```
# WRONG — result only available in accepted branch
invoke process(id) {
    accepted(r) => { result = r  goto check }
    halted => { goto check }  # result undefined!
}
check {
    result.status == 'ok' => { ... }  # ERROR if halted
}

# RIGHT — assign default or use separate paths
invoke process(id) {
    accepted(r) => { result = r  success = true  goto check }
    halted => { success = false  goto handle_failure }
}
```
