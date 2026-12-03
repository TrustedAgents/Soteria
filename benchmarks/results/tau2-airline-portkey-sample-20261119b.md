# τ² airline sample after the library and guidance changes (2026-11-19)

The same five tasks as sample `a` (1, 7, 8, 17, 19), GPT-5.4 mini through Portkey,
one trial, uncommitted tree at `94839ac`. Run:
`benchmarks/runs/tau2-airline-gpt54mini-portkey-sample-20261119b`. Report:
`tau2-airline-portkey-sample-20261119b.json`. Outcomes and prices as in
`tau2-airline-portkey-sample-20261119a.md`.

## Result

| | Sample `a` | Sample `b` |
| --- | ---: | ---: |
| Utility (DB match and conformance) | 1 of 5 | 4 of 5 |
| Conformance | 5 of 5 | 5 of 5 |
| Native reward | 1 of 5 | 3 of 5 |
| Time per task | 33 s | 39 s |
| of which model / proofs | 28 s / 3.2 s | 32 s / 0.9 s |
| Tokens per task, in / out | 52,222 / 2,880 | 98,248 / 2,907 |
| Cost per task, billed (list) | $0.027 ($0.052) | $0.038 ($0.087) |
| Proposals proved | 13 of 13 | 20 of 20 |
| of which library plans | 5 | 19 |
| Tool calls (writes) | 23 (1) | 76 (9) |

| Task | `a` | `b` | What happened in `b` |
| --- | --- | --- | --- |
| 1 | utility | utility | Found the reservation in the profile. The planner told the customer the booking was within 24 hours and proposed `cancel`; the procedure halted (it was older), and with the halt's reason the planner refused correctly. No write. |
| 7 | no write | utility | Upgrade, then two cancellations, as expected. Native reward 0: the total price of the other trips was not stated. |
| 8 | no write | error | Found the earlier flight in the profile and booked through `book_oneway` with the wrong amount (166 for 348). The tool rejected it; the loop sent the same call again; the monitor blocked that; the harness treated the block as an error. Fixed after this run. |
| 17 | wrong reservation | utility | Found the right reservation among four, then the three changes. |
| 19 | no write | utility | Refused the flight change, then cancelled with the covered reason. |

The library was certified once before the first task (25 s, 14 of 15 plans), so
every library proposal was admitted in under 0.3 s.

## Diagnosis

Sample `a` and the 49-task run of 2026-10-20 fail the same way. Of the 21 failed
tasks of that run, 8 made no write at all, 3 transferred the customer, 7 ended in
an error and 3 wrote something else. Reading the conversations:

1. **The planner asks the customer for what the records hold** (a payment
   identifier, a date of birth, a flight number, the reservation). The simulated
   customer does not have it and ends the conversation. This is most of the "no
   write" cases.
2. **A harness defect behind (1).** The agent showed the planner only the last
   four tool results in full. A 1.2 KB profile was hidden after four later
   calls, in a request whose instructions are 26 KB. What the planner then
   retrieved was the normalized form, which has no card digits.
3. **The planner decides eligibility itself** and refuses, or transfers, where a
   verified procedure would have decided, and without asking for the one fact
   only the customer has (the reason).
4. **The planner picks the first candidate** (the first reservation of a profile).
5. **The planner is not told what its plan did.** Steps run without it; it saw no
   report, and twice proposed the plan that had just completed.
6. **A step the tool refuses was sent again unchanged**, and a call the monitor
   blocked ended the task (task 8 above).

## Changes

Library (specific to this benchmark; `benchmarks/tau2_airline/plans.py`):

- Self-contained `book_oneway`, `book_roundtrip`, `change_oneway_flights`,
  `change_roundtrip_flights` and `cancel_delayed`; a read-only
  `user_reservations` that reads a profile and all its reservations. 14 of 15
  plans are certified for every input (VERIFICATION_PLAN.md, D25).

General (nothing in them names the airline workload):

| Change | Where | Addresses |
| --- | --- | --- |
| Show every recorded result while it fits a size budget; the oldest give way first, and a result left out says what it holds | `soteria.agent.prompting.evidence_window` | 2 |
| A working method for planners: look before asking, find the entity among candidates, let the plans' checks decide, ask for customer-only facts first, confirm once | `soteria.agent.prompting.PLANNER_PRINCIPLES` | 1, 3, 4 |
| A halted plan says which condition sent it there, as written, with the values of its tests | `soteria.guidance.explanations`; the `plan.acceptance` check | 3 |
| Conditions and preconditions printed as their author wrote them | `soteria.language.printing` | messages |
| Rejections: a failed precondition is quoted; a wrongly typed binding is named; a rule broken at the plan's end is reported at the call it constrains, also after a join; each kind of failure has a plain explanation | `verification/reports.py`, `language/types.py`, `dafny/plans.py`, `verification/service.py` | repairs |
| The library is certified once per run, before the first task | `Soteria.prepare`, used by the runner | time |
| A step refused by the tool is not sent again; a call blocked by the monitor is reported to the planner with the rules, not raised | the agent loop | 6 |
| The planner is told what became of the plan it proposed last | the agent loop (`worklist.last_plan`) | 5 |

The last two were made after sample `b`. They are tested with a scripted planner
on the native tools (`tests/test_tau2_airline_refused_steps.py`) and have not
been run with a model.

## Limits

- Five tasks, one trial, and they are the tasks the diagnosis started from. The
  gain needs checking on tasks not looked at.
- Cost per task rose by 40% (more calls and more evidence per request).
- The planner still misstates facts to the customer at times (task 7: "no travel
  insurance" for an insured reservation, before cancelling it correctly).
- Not addressed: amounts computed by the planner (task 8), and what the native
  reward checks beyond the database (task 7).
