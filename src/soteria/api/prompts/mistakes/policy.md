# Policy-Sensitive Task Mistakes

These mistakes occur when handling tasks that have policy requirements.

## CRITICAL: When modifying flights, always preserve the original origin and destination

Policy: reservations can be modified **without changing origin, destination, or trip type**.  
When searching for replacement flights before invoking `update_flights`, you MUST use
`reservation.origin` and `reservation.destination` from `get_reservation_details` — **not**
any origin/destination values from user messages or `llm_eval` output.

```python
# WRONG — using user-provided or llm_eval-derived destination
@state
def search_flights():
    desired: ... = llm_eval(infer(user_message), hint='Extract requested flights', ...)
    flights = call(search_direct_flight, desired.origin, desired.destination, desired.date)
    goto(invoke_update)

# RIGHT — use the reservation's existing origin/destination
@state
def search_flights():
    flights = call(search_direct_flight,
                   reservation.origin,       # from get_reservation_details output
                   reservation.destination,  # from get_reservation_details output
                   new_date)                 # only the date/count changes
    goto(invoke_update)
```

If the user requests a route change (different origin or destination), that violates policy.
Inform the user and do NOT invoke `update_flights` for that request.

## CRITICAL: Payment IDs must come from get_user_details, not user messages

Policy: all payment methods used in a booking must exist in the user's profile.  
When booking a flight, you MUST call `get_user_details` first, then select
`payment_id` values **only** from the `user.payment_methods` dict returned by
that call.  Never fabricate payment IDs or use IDs provided by the user in
conversation — they must be verified against the profile.

```python
# WRONG — using a payment_id from user message or llm_eval without profile check
@state
def book():
    result = call(book_reservation, user_id, ..., payment_methods=[
        Payment.make('user_provided_card_123', amount)  # NOT verified
    ])
    goto(done)

# RIGHT — obtain payment_id from get_user_details output
@state
def get_user():
    user = call(get_user_details, user_id)
    goto(select_payment)

@state
def select_payment():
    chosen_payment: str = llm_eval(
        infer(user.payment_methods),
        hint='Select a valid payment_id from user profile',
        ensures='chosen_payment != "" and has_key(user.payment_methods, chosen_payment)'
    )
    goto(book)

@state
def book():
    result = call(book_reservation, user_id, ..., payment_methods=[
        Payment.make(chosen_payment, amount)
    ])
    goto(done)
```

## CRITICAL: Flight numbers in get_flight_status must come from a verified reservation

Policy: flight status checks must use a flight number from a verified reservation.  
When calling `get_flight_status`, the `flight_number` argument MUST come directly
from the `reservation.flights` list returned by `get_reservation_details` — NOT
from user messages, `llm_eval` output, or any other source.

```python
# WRONG — using a flight number from llm_eval or user message
@state
def check_status():
    status = call(get_flight_status, flight_number_from_user, date)
    goto(done)

# RIGHT — use flight_number from the reservation's flights list
@state
def get_reservation():
    reservation = call(get_reservation_details, reservation_id)
    goto(check_status)

@state
def check_status():
    # Use reservation.flights[0].flight_number (or loop via for_each)
    status = call(get_flight_status,
                  reservation.flights[0].flight_number,  # from reservation
                  reservation.flights[0].date)
    goto(done)
```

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
