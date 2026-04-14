# Variable and Data Flow Mistakes

These errors occur when variables are used incorrectly in the plan.

## Updates are **parallel** — no sequential dependencies in same transition

All RHS expressions evaluate using PRE-UPDATE values:
```
# WRONG — y sees OLD value of x (before update)
state {
    { call get_data()
      x = $__result__
      y = x.field        # BUG: x is still undefined here!
      goto next }
}

# RIGHT — split into two states
state1 {
    { call get_data()
      x = $__result__
      goto state2 }
}
state2 {
    { y = x.field        # NOW x has the value from state1
      goto next }
}
```

## $__result__ only valid in same transition's updates

```
# WRONG — $__result__ doesn't exist in guards
state {
    $__result__.status == 'ok' => { ... }  # ERROR
}

# RIGHT — store result, check in next state
call_state {
    { call get_status()
      result = $__result__
      goto check_state }
}
check_state {
    result.status == 'ok' => { ... }
}
```

## Don't put computed values in inputs

`inputs` are for USER-PROVIDED values only:
```
# WRONG
inputs { total: int = amount * 2 }

# RIGHT
inputs { amount: int = 50 }
# ... then compute total in a state update
```

## $__result__ is not propagated to downstream states

`$__result__` is only available in the current transition's update block. It's dropped after `goto`. If you need it later, save it to a named variable.
