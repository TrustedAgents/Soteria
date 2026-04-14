# Structural Mistakes

These errors cause plans to be structurally invalid — dead ends, unreachable states, or no success paths.

## Only halting states — no accepting states

**Symptom**: Verification fails with "no success path exists"

**Wrong pattern**: Deciding the entire task is impossible and only having halting states
```
plan main {
    inputs { ... }
    start { { goto cannot_do } }
    halting cannot_do
}
```

**Right pattern**: Complete achievable sub-tasks, halt only for genuinely impossible parts
```
plan main {
    inputs { ... }

    # Complete task A (achievable)
    do_task_a {
        { call perform_a(...) goto check_b }
    }

    # Attempt task B (may fail)
    check_b {
        can_do_b => { call perform_b(...) goto done }
        otherwise => { goto partial_success }
    }

    accepting done           # Full success
    accepting partial_success # Partial success is still accepting!
    halting impossible       # Only if NOTHING can be done
}
```

**Key insight**: A plan that can only halt is rejected. Always look for SOME success path.

## Unreachable states

**Symptom**: "state X is not reachable" or "dead end"

Every state must be:
- Reachable FROM the initial state
- Able to reach an accepting OR halting state

## Undefined state references

**Symptom**: "state X used in goto but never declared"

Every `goto X` must have a corresponding state block or terminal declaration:
```
accepting X    # or
halting X      # or
X { ... }      # state block
```
