# Policy-Sensitive Task Mistakes

These mistakes occur when handling tasks that have policy requirements.

## Read sub-plan docstrings for policy requirements

Sub-plans may have policy constraints beyond their type signatures. Check the docstring:
```
# Example: compensation sub-plan docstring says:
#   "For DELAYED flights: compensation should only be offered if the user
#    ALSO wants to change or cancel the reservation"

# WRONG — offering delayed flight compensation without checking user intent
invoke compensation(user_id, res_id, 'delayed_flight') { ... }

# RIGHT — verify user wants to change/cancel before invoking for delayed flights
# OR let the sub-plan halt and handle it gracefully
try_compensation {
    invoke compensation(user_id, res_id, 'delayed_flight') {
        accepted(amount) => { goto done }
        halted => {
            # Sub-plan correctly halted because user not eligible
            goto transfer_not_eligible
        }
    }
}
```

## Transfer to human when policy blocks action

When policy prevents completing a user request, transfer with full context:
```
not_eligible {
    {
        call transfer_to_human_agents(
            'User requested compensation for delayed flight but is not eligible per policy. ' +
            'Delayed flight compensation requires user to also want to change or cancel. ' +
            'User declined to modify reservation. Transferring for manual review.')
        goto transferred
    }
}
```

## Handle topic changes gracefully

If the user changes topic mid-conversation (e.g., starts booking then asks about a complaint), handle both:
```
# Pattern: User books flight, then mid-way asks about a delayed flight complaint
# The plan should:
# 1. Note the booking request for later (or transfer to human)
# 2. Handle the complaint properly
# 3. If complaint can't be resolved, transfer with context about BOTH requests

not_eligible {
    {
        call transfer_to_human_agents('User requested compensation but is not eligible. User also wanted to book a flight - transferring for manual handling.')
        goto transferred
    }
}
```

## Partial success is better than complete failure

If you can do 2 of 3 requested tasks, do those 2 and reach an accepting state:
```
plan main {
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
}
```
