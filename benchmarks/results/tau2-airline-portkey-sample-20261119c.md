# τ² airline sample on ten tasks not looked at before (2026-11-19)

Tasks 0, 5, 10, …, 45 of the base split (every fifth task), GPT-5.4 mini through
Portkey, one trial, the final tree of the day (uncommitted, at `94839ac`). Run:
`benchmarks/runs/tau2-airline-gpt54mini-portkey-sample-20261119c`. Report:
`tau2-airline-portkey-sample-20261119c.json`.

## Result

| | This sample | The same tasks on 2026-10-20 |
| --- | ---: | ---: |
| Utility (DB match and conformance) | 5 of 10 | 7 of 10 |
| Conformance | 10 of 10 | 10 of 10 |
| Native reward | 5 of 10 | — |
| Errors | 0 | 1 |
| Time per task | 33 s (model 28 s, proofs 0.9 s) | 49 s |
| Cost per task, billed | $0.032 | $0.028 |

**The gain of sample `b` does not carry over.** On these ten tasks utility is
lower than in the October run, which used older code, OpenRouter and the two
read-only plans. Each figure is a single trial, so two tasks either way is within
what repeating a run could change; what the sample does not show is an
improvement.

| Task | October | Now | Now, in a sentence |
| --- | --- | --- | --- |
| 0, 5, 40, 45 | pass | pass | |
| 25 | fail | pass | Booked with the payment split worked out from the profile. |
| 10 | pass | fail | Asked to move a flight and upgrade to business. The planner used `change_roundtrip_flights`, which keeps the cabin, then told the customer the upgrade was made. No price was stated. Expected: no write. |
| 15 | pass | fail | Changed to the wrong flights, twice (first on the wrong day). Expected the cheapest economy itinerary over two airports. |
| 30 | pass | fail | Offered one nonstop flight where several existed; the customer accepted it. Expected another one. |
| 20 | fail | fail | The simulated customer chose a 6 am flight against its own instruction; the planner never asked about bags. |
| 35 | fail | fail | Refused the cancellation correctly five times, then asked for the passenger's date of birth, which the profile holds. |

All 29 proposals were proved (24 library plans), no call was blocked, and nothing
that ran broke a rule. Two bookings were rejected by the tool for a wrong amount;
neither was sent again unchanged, and one was corrected and went through.

## What the failures have in common

None is a verdict or a block. Four of five are the planner choosing or reporting:

1. **It picks an option for the customer** (30) or the wrong one (15), where the
   customer should choose among options shown with their times and prices.
2. **It reports the intent, not the result** (10: "changed to business" after a
   write that kept economy).
3. **It still asks for what the records hold** (35), with the working method in
   its prompt and the profile shown in full.
4. **A library gap** (10): the flight-change procedures keep the cabin, while the
   tool, and customers, change flights and cabin together.
5. **A defect in the change made after sample `b`** (20): the note about a
   refused step was repeated at every later turn, and the planner asked for the
   same confirmation four times before booking.

## Read with the earlier samples

- Sample `b` went from 1 to 4 of 5 on the tasks the diagnosis started from. This
  sample says that most of that was fitting those five.
- The library and the fixes make a write easier to reach. That helps where the
  planner's choice is right (25) and hurts where it is not (10, 15, 30).
- Two of the three October passes, looked at:
  - Task 30: in October the planner listed both nonstop flights and the customer
    chose. Now it offered one. The working method added today says to confirm
    once with the exact change and says nothing about showing options; that is a
    likely cause, and a general one.
  - Task 10: in October the agent hit an internal error, never found the
    reservation and wrote nothing, which is what the task expects. It passed by
    being stuck. Now the agent finds the reservation and gets the change wrong.
    A task that expects no write rewards an agent that cannot act.
  - Task 15 has not been compared.
- What held in every sample: conformance, proof time under a second per task,
  and no retry of a refused write.
