# Guard Feasibility Mistakes

These errors occur when guards are contradictory or redundant, making states unreachable.

## Guards must be exhaustive

If a state has multiple guarded arms, they must cover all cases:
```
# WRONG — what if x == 0?
state {
    x > 0 => { goto positive }
    x < 0 => { goto negative }
}

# RIGHT — use otherwise for the remaining case
state {
    x > 0 => { goto positive }
    x < 0 => { goto negative }
    otherwise => { goto zero }
}
```

## Don't add redundant guards after llm_eval ensures

If `llm_eval ensures { x != '' }`, then `x != ''` is GUARANTEED. Don't re-check it:
```
# WRONG — otherwise branch is unreachable (verification fails)
select {
    llm_eval chosen: str = infer(items) {
        ensures { chosen != '' AND seq_contains(items, chosen) }
        goto use_chosen
    }
}
use_chosen {
    chosen != '' => { call do_something(chosen) goto done }
    otherwise => { goto error }  # UNREACHABLE — llm_eval already ensures chosen != ''
}

# RIGHT — trust the ensures, no redundant guard needed
select {
    llm_eval chosen: str = infer(items) {
        ensures { chosen != '' AND seq_contains(items, chosen) }
        goto use_chosen
    }
}
use_chosen {
    { call do_something(chosen) goto done }  # Unconditional — ensures guarantees validity
}
```

## Path condition infeasibility

**Symptom**: "Path condition is infeasible at state X"

This means the guards along the path to state X contradict each other. The state can never be reached.

**Common cause**: An llm_eval `ensures` clause makes a downstream branch impossible.

**Fix**: Remove the impossible branch entirely, or rethink the guard logic.
