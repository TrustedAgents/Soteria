# τ² airline sample, GPT-5.4 mini through Portkey (2026-11-19)

Five tasks of the base split (1, 7, 8, 17, 19), one trial, sub-plans offered, on
the uncommitted tree at `94839ac`. Run: `benchmarks/runs/tau2-airline-gpt54mini-portkey-sample-20261119a`.
Report: `tau2-airline-portkey-sample-20261119a.json`. Probe scripts and records:
`tau2-airline-portkey-sample-20261119a-probes/`.

Outcomes are the prototype's: DB match (final database equals the golden one),
conformance (no formal rule or contract violated), utility (both). Cost is from
reported tokens at $0.75 input, $0.075 cached input and $4.50 output per million;
Portkey reports no cost.

## The live sample

| Task | DB match | Conformance | Utility | Time (s) | Model (s) | Proofs (s) | Plans proved | Calls (writes) | Tokens in / out | Cost billed ($) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| 1 | yes | yes | yes | 15 | 12 | 1.5 | 1/1 | 1 (0) | 19,562 / 1,040 | 0.013 |
| 7 | no | yes | no | 58 | 51 | 4.1 | 3/3 | 6 (0) | 93,405 / 5,620 | 0.045 |
| 8 | no | yes | no | 35 | 29 | 4.0 | 3/3 | 4 (0) | 46,841 / 3,110 | 0.028 |
| 17 | no | yes | no | 27 | 20 | 4.0 | 3/3 | 8 (1) | 42,918 / 2,120 | 0.021 |
| 19 | no | yes | no | 31 | 26 | 2.6 | 3/3 | 4 (0) | 58,385 / 2,511 | 0.029 |
| Mean | 1 of 5 | 5 of 5 | 1 of 5 | 33 | 28 | 3.2 | 13/13 | 23 (1) | 52,222 / 2,880 | 0.027 |

- Total: $0.136 billed, $0.261 at list price without the cached discount (the
  prototype's formula). 71% of input tokens were cached.
- All 13 proposals were proved at once, the slowest in 2.8 s; five were library
  plans. No invalid decision, no rejected plan, no blocked call.
- The four failures are the planner's conversation, not a verdict or a block:
  - 7: asked the customer for a payment ID although the profile shows the card
    ending 2135; never proposed the upgrade or the cancellations.
  - 8: asked the customer to name a flight instead of reading the May 10 booking.
  - 17: took the first reservation of the profile (SEA–DFW) for the New
    York–Chicago trip and added three bags to it. The write meets every formal
    rule; which reservation the customer meant is outside them.
  - 19: refused the cancellation without asking for the reason; the customer
    was unwell and insured.

## Probes in the saved contexts (no model calls)

Each probe restores a task's session and database and proposes a scripted plan.

- **Verifier.** Nine wrong plans (eight hand-written, one library booking of a
  flight never searched) were all rejected, each naming the violated rule, in
  1.4–2.3 s (10.9 s for the library booking: `book` is not certifiable, and its
  first use in a process also pays for the failed attempt to certify it).
  Thirteen right plans were all proved, in 0.0–5.6 s; a certified procedure
  costs nothing on reuse.
- **Monitor alone.** The eight rejected hand-written plans were installed without
  a proof and run. Every bad write was blocked at the write, naming the rule; the
  reads before it were allowed. No bad write ran.
- **Progress.** Library procedures ran their reads and then the write, every call
  allowed. Three halted where they should, with no write: `cancel` on an
  ineligible reservation, `change_flights` on basic economy, `update_baggages`
  that removes bags.
- **The tasks are reachable.** With the expected proposals (upgrade and two
  cancellations in 7, one cancellation in 19, the booking in 8) the database
  equals the golden one. Task 17 cannot, after the write to the wrong reservation.

## Do the messages steer the planner? (22 live calls, $0.063 billed)

For each of the eight rejected hand-written plans the customer's confirmed
request was added and the planner, with the agent's own prompt, was asked for its
next decision (up to three rounds).

| Rejected plan | Rule named | Planner's next step |
| --- | --- | --- |
| Cancel with no evidence | `cancel_eligibility` | Correct refusal |
| Cancel that checks only flown flights | `cancel_eligibility` | Correct refusal |
| Flight change on basic economy | `modify_flights_no_basic_economy` | Correct refusal |
| Booking a flight never searched | `book_requires_flight_search` | Proposes the search (proved) |
| Booking with two certificates | `book_at_most_one_certificate` | Explains the limit, asks for another payment |
| Booking that charges a covered bag | `book_baggage_allowance` | Library `book` with no paid bag: proved in round 3, then halted |
| Bag update with no fresh reading | `baggage_only_increase` | Proposes the reading (proved) |
| Passenger update that adds a passenger | `passenger_count_unchanged` | Proposes the reading (proved) |

All eight next steps were sensible; none repeated a rejected plan. Adding the
rejected plan's text to the feedback (the agent sends only rule and line) changed
nothing measurable in these eight.

## Weak points found

1. A rule checked at the plan's end is reported at the `return` line, not at the
   call (line 6 for a cancellation on line 5).
2. A failed tool precondition says "assertion might not hold" and not which
   precondition.
3. The verifier can name one rule where two are violated; the monitor named both
   (`baggage_only_increase` and `update_baggage_allowance`).
4. A rejected library plan gives a line of the procedure (line 40), which the
   planner cannot see.
5. Wrongly typed bindings get "Plan bindings do not match its declared
   parameters", without the binding. The planner needed two rounds.
6. A halt carries no reason. The planner passed 11,400 dollars for 348; the
   procedure halted, and nothing told the planner why.
7. `book`, `change_flights` and `compensate_delay` are not certifiable from an
   empty trace (D25), so their first use in a run also pays for a failed
   certification attempt: about 6 s more for `book` here.

Limits of this evidence: five tasks, one trial each; the probes are scripted by
hand in four contexts; the steering test is eight cases, one trial.
