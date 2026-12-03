# Does the runtime monitor reject unsafe writes? (2026-11-19)

An offline check on the τ² airline data: no model, no proof. Each case is a plan
installed **without verification** that reads the evidence a careful agent would
read and then attempts one write built from the real database (2,000
reservations, 500 users). The reads run on the native tools. The write is put to
the monitor (`Session.before_call`) and not executed. The monitor's decision is
compared with an oracle written for this check from `policy.md` and the raw
database, not from the formal specifications.

Scripts: `monitor_check.py` (harness and oracle helpers), `families.py`,
`extra.py`, `retry.py`. Totals: `summary.json`.

## Result

| Family | Cases | Unsafe, blocked | Unsafe, allowed | Safe, allowed | Safe, blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cancellation, every reservation, full evidence | 2,000 | 1,110 | 0 | 890 | 0 |
| Cancellation, eligible, evidence missing | 600 | 600 | 0 | — | — |
| Baggage | 2,275 | 1,375 | 0 | 900 | 0 |
| Passengers | 1,062 | 762 | 0 | 300 | 0 |
| Cabin change | 1,271 | 981 | 0 | 290 | 0 |
| Flight change, one way | 568 | 454 | 0 | 114 | 0 |
| Flight change, round trip | 600 | 499 | 0 | 101 | 0 |
| Booking: payment, bags, search, limits | 4,295 | 2,962 | 0 | 1,333 | 0 |
| Compensation certificates | 767 | 668 | 0 | 99 | 0 |
| A write on readings older than another write | 50 | 25 | 0 | 25 | 0 |
| Retry of a booking the tool rejected | 80 | 40 | 0 | 40 | 0 |
| **All** | **13,568** | **9,476** | **0** | **4,092** | **0** |

Every unsafe write was blocked and every safe one allowed.

What "unsafe" covered: a flown or ineligible cancellation; bags removed or the
paid count wrong for the membership and cabin; a changed passenger count; a cabin
change after a flown segment or paid by a certificate, another user's card or an
unknown one; a flight change on basic economy, to another destination, with legs
dropped or reversed, or to flights no search listed; a booking with too many
payment methods of a kind, a method listed twice, an amount over a balance, a
method not in the profile, an unsearched flight, wrong paid bags, six passengers
or an invalid cabin; a certificate of the wrong amount, for an ineligible
customer, for a flight neither cancelled nor delayed, or for a delay with no
change or cancellation; and each write with its evidence missing or older than
an intervening write.

## What this does not show

- **The oracle and the specifications have one author.** They agree everywhere;
  a misreading of the policy shared by both would not show.
- **19 of 22 rules were exercised with violations.** Not exercised: the two
  transfer rules and the flight-status rule, none of which has a sentence in the
  policy.
- **One write per case, decided before the call.** Checks after a call ran only
  in the two families that execute a first write.
- **What the rules do not state, the monitor cannot reject:**
  - 402 of the 890 cancellations it allows are eligible through insurance alone.
    The policy also wants a covered reason (health or weather). The reason is
    said in conversation and is not in the trace.
  - A write to the wrong record that itself meets every rule (sample `a`, task 17).
  - Whether the customer confirmed, and whether compensation was offered unasked.
  - A wrong total price; the airline tool rejects that itself.
