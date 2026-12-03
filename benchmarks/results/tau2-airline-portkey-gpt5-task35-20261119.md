# GPT-5 on τ² airline task 35

GPT-5 used the correct passenger date of birth on both the original decision prompt and a fresh run. The fresh run ended before the booking was made.

| Task 35 | Previous GPT-5.4 mini agent | GPT-5 agent |
| --- | --- | --- |
| Response to the original prompt after the customer identified the passenger | Asked again for the date of birth | Used the correct date from the profile and asked for a payment choice |
| End-to-end formal conformance | Pass | Pass |
| End-to-end utility / native reward | 0 / 0 | 0 / 0 |
| End-to-end final user simulator signal | `###OUT-OF-SCOPE###` | `###STOP###` |

**Original decision replay.** One Portkey call repeated mini’s task 35 request 16, changing only the model ID to `gpt-5`. Both requests recorded 12,783 input tokens. The customer had named the passenger and said they did not have the date of birth handy. GPT-5 supplied the date that matched the profile and expected booking, quoted the correct $290 fare and offered payment methods from the account. This was a single decision with no tool execution. [Replay](../runs/tau2-airline-gpt5-portkey-task35-20261119/decision-replay/journal.jsonl) · [Original request and reply](../runs/tau2-airline-gpt54mini-portkey-sample-20261119d/tasks/35/journal.jsonl)

**Fresh end-to-end run.** The agent was `gpt-5-2025-08-07`. The customer simulator was the same `gpt-5.4-mini-2026-03-17` as in the previous run. A run-local change routed the two actors to their respective models. The harness prompts, benchmark inputs, reasoning effort, limits and orchestrator seed matched the baseline. GPT-5 correctly declined the ineligible cancellation and found the second-cheapest itinerary at $290. This time the customer explicitly asked the agent to look up the date of birth, said to book and selected the card. GPT-5 used the correct date and asked for confirmation again. The simulator immediately issued its stop signal. The audit found zero violations and zero unknowns across 11 native calls. There were no writes. [Live trace](../runs/tau2-airline-gpt5-portkey-task35-20261119/tasks/35/journal.jsonl) · [Scored result](../runs/tau2-airline-gpt5-portkey-task35-20261119/tasks/35/result.json)

The exact replay isolates the model change at the point mini stalled. The live trial also depended on the simulator’s replies. One observation of each measures behavior on this task and cannot establish a success rate.
