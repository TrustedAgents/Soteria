# Airline: policy coverage of the formal specifications

`policy.md` is the τ² airline policy (copied unchanged from the τ² data, MIT
licence). `policies.py` holds the formal specifications, `catalog.py` the tool
contracts, `plans.py` the procedures and their contracts. The source of the
specifications is the prototype's `airline_specs.py` (29 entries); this table
records how that set was checked against the policy on 2026-11-18.

- **Removed** entries repeated another entry or are implied by the rest.
- **Added** rules are stated by the policy over tool calls, and no entry or tool
  contract covered them.
- **Not formal** rules need the conversation and stay instructions to the agent.

22 entries remain: 20 from the prototype, 2 added. Every entry is `tau2.<name>`.

## Book flight

| Policy | Covered by | Note |
| --- | --- | --- |
| Obtain the user id first | `book_payment_from_user_profile` | Removed `user_check_before_book` and `book_uses_user_output`: the kept entry already requires a lookup of the booking user. |
| Ask for trip type, origin, destination; collect passenger details | Not formal | |
| Same cabin on all flights | One `cabin` argument | |
| At most five passengers | Contract of `book_reservation` | |
| At most one certificate, one credit card, three gift cards | `book_at_most_one_certificate`, `book_at_most_one_credit_card`, `book_at_most_three_gift_cards` | |
| Payment methods are in the user profile | `book_payment_from_user_profile` | Removed `book_payment_ids_in_profile`: the same formula. |
| Gift card and certificate amounts within their balance | `book_gift_card_within_balance`, `book_certificate_within_balance` | Implicit in the policy; the tool also checks. |
| Free checked bags by membership and cabin; each extra bag is paid | `book_baggage_allowance` | **Added.** The tool charges whatever count it is given. |
| Do not add bags the user does not need; offer insurance | Not formal | |
| The flights come from a search | `book_requires_flight_search` | |

## Modify flight

| Policy | Covered by | Note |
| --- | --- | --- |
| Obtain the user id | Not formal | The user states it; no tool call shows it. |
| Obtain the reservation id | `modify_flights_no_basic_economy`, `baggage_only_increase`, `passenger_count_unchanged` | Removed `reservation_check_before_update` and `update_uses_reservation_output`: each kept entry requires a fresh lookup of the same reservation. |
| Basic economy flights cannot be modified | `modify_flights_no_basic_economy` | |
| Origin, destination and trip type stay | `modify_flights_same_origin_dest` | |
| No cabin change after a flown segment | `change_cabin_no_flown_segments` | The prototype's entry only required a lookup. This port already states the rule. |
| Cabin is the same on all flights; price difference | One `cabin` argument; computed by the tool | |
| Bags can be added, not removed | `baggage_only_increase` | |
| Added bags follow the same allowance | `update_baggage_allowance` | **Added.** All 2,000 reservations in the τ² data satisfy it; the tool does not check it. |
| No insurance after booking | No tool can add it | |
| Passenger count cannot change | `passenger_count_unchanged` | |
| One gift card or credit card from the profile pays for a flight change | `modify_payment_not_certificate` | |

## Cancel flight

| Policy | Covered by | Note |
| --- | --- | --- |
| Obtain the user id; obtain the reason | Not formal | |
| Obtain the reservation id | `cancel_no_flown_segments` | Removed `reservation_check_before_cancel` and `cancel_uses_reservation_output`: implied. |
| Nothing flown | `cancel_no_flown_segments` | |
| Within 24 hours, cancelled by the airline, business, or insured | `cancel_eligibility` | That the reason is one the insurance covers is not formal. |

## Refunds and compensation

| Policy | Covered by | Note |
| --- | --- | --- |
| Do not offer compensation unasked | Not formal | |
| Only silver or gold members, insured or business travellers | `cert_eligibility` | Removed `cert_requires_user_and_reservation`: implied. |
| Confirm the facts first | `cert_eligibility`, `cert_cancelled_flight_amount` | Removed `cert_requires_flight_status_check`: the amount entry requires the observed status. |
| $100 per passenger for a cancelled flight | `cert_cancelled_flight_amount` | |
| $50 per passenger for a delayed flight, after changing or cancelling the reservation | `cert_cancelled_flight_amount` | **Completed.** The entry accepted the $50 without a change or cancellation. |
| No compensation for any other reason | `cert_cancelled_flight_amount` | The status must be cancelled or delayed. |

## Transfer

| Policy | Covered by | Note |
| --- | --- | --- |
| Transfer if and only if the request is out of scope | Not formal | |
| — | `transfer_after_reservation_requires_flown_check`, `transfer_requires_reservation_context`, `flight_status_requires_reservation_context` | No sentence of the policy states these. Kept as the prototype's due-diligence rules. |

## Procedure contracts

Each procedure in `plans.py` returns its write's result and carries the
`ensures` of the prototype sub-plan it replaces (`plans/airline/*.plan`). Each
gathers its own evidence, searches included, so it is verified once for every
input and a use is admitted from that certificate:

| Procedure | Prototype sub-plan | Guaranteed of the result | Certified (s) |
| --- | --- | --- | ---: |
| `cancel` | `cancel_flight` | Status is `cancelled`. | 1.8 |
| `update_baggages` | `update_baggages` | Same reservation; the two bag counts as requested. | 2.6 |
| `update_passengers` | `update_passengers` | Same reservation. | 1.4 |
| `change_cabin` | `update_flights` | Same reservation; the requested cabin. | 2.5 |
| `change_oneway_flights`, `change_roundtrip_flights` | `update_flights` | Same reservation; the cabin given (the current one to keep it). One write changes flights and cabin. | 6.9, 13.4 |
| `book_oneway`, `book_roundtrip` | `book_oneway`, `book_roundtrip` | User, route, trip type, cabin, bag counts and insurance as requested. | 6.2, 12.2 |
| `compensate` | `compensation` | A certificate of a positive amount was sent to the user (as an effect clause). | 1.9 |
| `cancel_delayed` | — | The reservation given was the only one cancelled, and a certificate of a positive amount was sent. | 5.6 |
| `compensate_delay` | `compensation` | As `compensate`. | not certified |

Observation plans, all certified: `inspect_reservation` (1.7 s), `search_route`
(1.3 s), `read_reservation` (1.3 s), `airports` (1.5 s; cities and their codes)
and `user_reservations` (5.9 s), which reads a profile and every reservation in
it, up to 16. Library version 5: 16 plans, 15 certified, about 22 s once per run.

- A prototype precondition that a guard tests here is not repeated: the procedure
  halts where the prototype's caller had to comply, and the halt says which
  condition failed.
- The booking and flight-change procedures search the route themselves, as the
  prototype's booking sub-plans do. The prototype's `update_flights` trusts its
  caller to have searched; here a changed leg must be in a search result of the
  procedure's own, and a leg that is kept is taken from the reservation.
- `compensation` is split because only the cancelled-flight case can be proved
  from the procedure's own calls. The delay case needs a change or cancellation
  in the session history, so `compensate_delay` is verified at each use.
  `cancel_delayed` does the cancellation and the certificate in one procedure and
  is certified.
- The certification limit is 30 s (`CERTIFICATION_SECONDS`), to admit the two
  round-trip procedures.

## Evidence

- All 15 gold booking and baggage actions of the τ² tasks satisfy the allowance
  rules. The gold actions contain no certificate.
- Two saved conversational traces that the 29 entries accepted violate the
  completed set (`tests/fixtures/tau2_conversational_cases.json`): a $50 delay
  certificate with no change or cancellation, and a third bag given free to a
  customer entitled to two.
