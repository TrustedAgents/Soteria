# Closing the three failures of the ten-task sample (2026-11-21)

Six small live runs (`e` to `j`, 13 task attempts) on the three tasks sample `d`
failed (10, 15, 35) and one it passed (20). GPT-5.4 mini through Portkey for
agent and customer, sub-plans on, one trial per attempt. **Tasks 10 and 15 now
pass. Task 35 reached the expected database in one of six attempts.** Formal
conformance was 13 of 13. Billed: $0.53 for the runs and $0.19 for about 40
single-request replays of recorded decisions, $0.72 in all (from reported
tokens; Portkey reports no cost).

| Run | Tree under test | 10 | 15 | 20 | 35 | Cost ($) |
| --- | --- | --- | --- | --- | --- | ---: |
| `e` | Cabin in the flight-change procedures; unrestricted message review | | pass | | fail | 0.086 |
| `f` | Review only after a write; library notes on prices and inputs | fail | | | fail | 0.060 |
| `g` | + records check; a hold on writes resting on unseen results | fail | | | fail (token gate) | 0.086 |
| `h` | Hold removed; records check keeps single values; amount principle; pricing notes | **pass** | **pass** | fail | database correct, cut off by the token gate after the write | 0.141 |
| `i` | + tool documentation; `airports` plan; records check drops alternatives | | | **pass** | fail (token gate before the write) | 0.109 |
| `j` | + token gate at the measured rate | | | | fail | 0.049 |

Results per run: `tau2-airline-portkey-sample-20261121{e..j}.json`. Journals:
`../runs/tau2-airline-gpt54mini-portkey-sample-20261121{e..j}/tasks/*/journal.jsonl`.

## What fixed what

- **15** (library). The customer wanted new flights and economy. The procedure
  kept the cabin, so two writes produced two refunds. The flight-change
  procedures now take the cabin and make one write. Pass in `e` and `h`.
- **10** (general principle + library notes). The planner asked for a yes before
  it knew the price, then wrote. With "if the change charges or refunds money,
  work out the total … and state it before you ask", and the library saying how
  a change is priced (a new cabin reprices every flight, times the passengers),
  it searched the return leg, quoted three totals, and the customer declined
  (ceiling $1,000). Expected: no write. One pass in one live attempt; six
  replays of the earlier decision points gave one direct write and one wrong
  quote ($327), so this is not reliable.
- **20** (harness defect found in `h`). The planner searched
  `origin="New York"` and found nothing. No tool description was ever shown to
  the planner; the native tools document their arguments ("three letters, such
  as 'JFK'"). The planner is now shown them, and the library has `airports`.
  Pass in `i`.
- **35**: no reliable fix. Each attempt failed on a different slip:

  | Run | What went wrong |
  | --- | --- |
  | `e` | The unrestricted review rewrote a correct "$290, HAT069 + HAT258" as "$300, HAT069 + HAT011". |
  | `f` | Asked twice for a date of birth the profile holds; never booked. |
  | `g` | The records check flagged "which payment method" (a choice); the forced re-decision named the wrong flights. |
  | `h` | Booked correctly. The token gate ended the task before the closing message. |
  | `i` | Records check caught the date-of-birth question and the planner went on. It then chose a card without asking; the token gate stopped the write. |
  | `j` | Records check caught it again. After the last confirmation the planner sent "I'm booking now" as a message; the customer ended the call. |

## What the checks did

- **Records check** (`--review`): 21 checks in `g` to `j`; 7 pointed at a
  value. On the final rules 3 are kept, each the recorded date of birth, and 4
  are dropped, each a choice among payment methods. A check is one request of
  the planner's prompt size. Task 35 went from 113,000 tokens and $0.030 (`f`)
  to 196,000 and $0.049 (`j`): 43,000 in three checks, the rest in two more
  planner decisions and a prompt 900 tokens longer.
- **Post-write review**: ran 4 times, changed nothing. Its one demonstrated use
  is a replay of sample `d`, task 15 (a false "economy" report corrected).
- **Every forced re-decision is a chance for this model to corrupt a correct
  message** (`e`, `g`). A check must be narrow and its trigger verified by the
  host; a broad one cost more than it gave.
- **Dropped**: holding a write when results were read since the customer last
  spoke. It fired on a procedure's own internal reading and the planner
  re-selected the write (`g`, task 10).

## Changes kept

| Where | Change | General? |
| --- | --- | --- |
| `benchmarks/tau2_airline/plans.py` | Cabin parameter in the two flight-change procedures; `airports`; notes on prices, inputs and how a change is charged. Version 5, 16 plans, 15 certified, 22 s per run | Library |
| `soteria/agent/prompting.py` | Principles: state the amount before asking; make a confirmed change before writing again. `RECORDS_CHECK`, `recorded_values`, `MESSAGE_REVIEW` | Yes |
| `benchmarks/tau2_airline/agent.py` | `tool_notes` (native tool documentation in the prompt); the two checks behind `--review` | Yes |
| `benchmarks/tau2_airline/transport.py` | Request gate at the measured tokens-per-byte rate. It counted bytes and ended tasks near 190,000 of a 250,000 allowance | Yes |

The last principle was tested only by replay of `j`'s final decision: 1 of 3
booked at once, 2 of 3 asked for one more yes, none announced a booking.

## Not established

- One trial per attempt. Tasks 10 and 20 each have one passing run on the
  changed tree; the other seven tasks of the sample have not been rerun since
  the prompt changed (tool documentation, two principles). A ten-task run is the
  missing regression check, about $0.45 with `--review`.
- The planner cannot price a change dependably. A read-only quote helper in the
  airline adapter would settle task 10, but adds a tool the paper's set lacks.
