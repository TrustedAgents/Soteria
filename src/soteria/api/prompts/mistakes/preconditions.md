# Precondition Feasibility Mistakes

These errors occur when tool preconditions cannot be satisfied given the guard conditions.

## llm_eval ensures must satisfy downstream preconditions

Check what the next action requires and add ALL those constraints to ensures:
```
# WRONG — downstream invoke requires id != '', but ensures doesn't guarantee it
llm_eval selected_id: str = infer(id_list) {
    ensures { seq_contains(id_list, selected_id) }  # Missing: selected_id != ''
    goto next
}

# RIGHT — ensures establishes all needed properties
llm_eval selected_id: str = infer(id_list) {
    ensures { selected_id != '' AND seq_contains(id_list, selected_id) }
    goto next
}
```

## seq_contains does NOT imply non-empty

An empty string `''` can be in a list. Add explicit check if needed:
```
ensures { x != '' AND seq_contains(list, x) }
```

## Field values may be empty — check before using

When calling tools that require non-empty fields, ensure the field is guaranteed non-empty:
```
# WRONG — reservation.created_at could be empty
check_24hrs {
    {
        call hours_difference(reservation.created_at, '2024-05-15T15:00:00')
        diff = $__result__
        goto decide
    }
}

# RIGHT — guard on non-empty field first
check_24hrs {
    reservation.created_at != '' => {
        call hours_difference(reservation.created_at, '2024-05-15T15:00:00')
        diff = $__result__
        goto decide
    }
    otherwise => {
        goto cannot_determine
    }
}
```

## Check tool preconditions in ensures clauses

If `llm_eval` output will be passed to a tool, ensure the output satisfies that tool's precondition:
```
# WRONG — get_reservation_details requires reservation_id != ''
llm_eval selected_id: str = infer(reservations) {
    hint 'Select the most recent reservation'
    ensures { seq_contains(seq_map(r -> r.reservation_id, reservations), selected_id) }
    # Missing: selected_id != ''
    goto fetch
}

# RIGHT — ensures satisfies tool precondition
llm_eval selected_id: str = infer(reservations) {
    hint 'Select the most recent reservation'
    ensures { selected_id != '' AND seq_contains(seq_map(r -> r.reservation_id, reservations), selected_id) }
    goto fetch
}
```
