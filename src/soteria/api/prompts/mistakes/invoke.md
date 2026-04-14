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
