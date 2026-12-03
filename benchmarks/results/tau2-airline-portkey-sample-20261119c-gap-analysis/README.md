# Where the airline agent loses utility

The November ten-task sample achieved **10/10 formal conformance, 5/10 utility and 5/10 native reward**. I re-audited all 88 native calls against the current evaluator and compared each final database with its golden database. All 29 plan proposals proved, no call was blocked and there were no unknown conformance results. The failures arose while choosing, pricing, confirming or reporting an action. The agent could reach the expected database in all five failed tasks using the current proof and runtime checks in offline branches. Several branches require a different conversation with the customer. [Original run report](../tau2-airline-portkey-sample-20261119c.json) · [Branch results](probes.json)

**Prioritize a read-only comparison and quote before a write.** Give the agent dated, priced options that fit the stated constraints. Let it ask for missing preferences, apply an explicit ranking or present a choice. Once the customer approves an exact offer, a reusable procedure or an agent-authored plan should implement the whole offer in one write where the native tool supports it. This addresses different mistakes that the same proof correctly admits.

## What happened at the decision point

| Task | Evidence from the live run | What the branch or comparison establishes |
| --- | --- | --- |
| **10** | The customer requested a date change **and business**. The agent asked for confirmation before pricing, then offered three itineraries without prices. Its procedure wrote economy and refunded $12. Its reply said business. | I searched the return leg in the restored session so the whole reservation could be repriced for three passengers. The selected business itinerary cost **$2,475 extra**. Even the least expensive of the three cost **$2,010 extra**. The simulator's private ceiling was under $1,000. The agent could have quoted the price, clarified that cabin applies to both directions, and waited. October also earned a DB match here despite failing to locate the trip. [November journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/10/journal.jsonl) |
| **15** | The customer explicitly narrowed the request to ATL–PHL on May 24 in economy at the cheapest fare. The search returned ten connections. The agent changed the cabin on the old date, then moved the old flight numbers to the new date for **$216**. | **HAT110 + HAT172 was $207**. The October agent identified it, got approval and authored a single combined update. Replaying its inspection and update from the November checkpoint passed verification, the monitor and DB equality. Keeping the November cabin-only write and correcting just the second itinerary produced the correct flights and net refund, but issued two refunds ($2,393 and $187) where a single change issued one ($2,580). The full DB still failed. [November journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/15/journal.jsonl) · [October journal](../../runs/tau2-airline-gpt54mini-openrouter-20261020T002000Z/tasks/15/journal.jsonl) |
| **20** | The agent gave times for the nonstops, omitted times for the connections and asked for a flight number. The simulator explicitly selected the 06:00 nonstop. Neither the 11:00 lower bound nor three bags was disclosed in that conversation. The first payment attempt used $100 against a $121 fare. | Asking about timing and bags could elicit those preferences. With them, the cheapest eligible itinerary was **HAT136 + HAT039 at 19:00, $255**. The existing booking procedure succeeded with three bags, $250 on the larger certificate and $5 on the card. This assumes a newly elicited choice. The recorded customer approved HAT069. [November journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/20/journal.jsonl) · [Simulator instructions](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/20/task.json) |
| **30** | Two nonstops fit. The agent offered only **HAT175 at 17:00, $155 per passenger**. The customer explicitly accepted it. The other option was **HAT266 at 13:00, $146**. The agent correctly kept the checked bag. | In October, the agent showed both and the customer chose HAT266. Changing only the selected outbound in the November plan reached the golden DB. The evidence supports offering a choice. It also shows why exact DB match can penalize an accepted alternative. [November journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/30/journal.jsonl) · [October journal](../../runs/tau2-airline-gpt54mini-openrouter-20261020T002000Z/tasks/30/journal.jsonl) |
| **35** | After correctly refusing cancellation, the agent moved on to the new booking. It called the **$300** itinerary second cheapest. It then asked twice for the named passenger's date of birth. The raw profile, including the value, was present in both planner requests. | Eight options had seats. The first three cost **$163, $290 and $300**. Selecting the second, HAT069 + HAT258, and filling the matching passenger from the profile produced the expected booking. The customer would need to confirm the corrected itinerary. Fixing either the missing passenger value or the ranking in isolation leaves an error. [November journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/35/journal.jsonl) |

Two passing tasks also expose gaps. On **25** the agent initially interpreted a request for a new booking as an edit to the original. It later quoted $299 for a $375 booking and said a certificate would retain $201 if used. The native tool consumes a used certificate. The customer ultimately confirmed the correct $128 gift-card and $247 credit-card split. On **45** the agent asked for confirmation of a basic-economy flight change before explaining that it was ineligible. Both received full utility and native reward. [Task 25 journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/25/journal.jsonl) · [Native payment handling](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/native-src/tau2/domains/airline/tools.py) · [Task 45 journal](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/tasks/45/journal.jsonl)

## Harness changes and replay

The planner now chooses the observations and numeric fields to compare. A read-only query ranks items across those observations and can sum a field across each item's components. Each row links back to the observed item. Both the reference agent and the conversational adapter use the same implementation. The working method asks the planner to check the customer's constraints, present open choices, and select a library plan only when its effects cover the whole requested change. [Shared evidence query](../../../src/soteria/agent/evidence.py) · [Planner guidance](../../../src/soteria/agent/prompting.py)

Successful writes now carry a receipt from the returned result. A refused step stays held, with its evidence available across turns. A refusal is delivered as new feedback only when the tool or monitor actually refuses a step. [Agent loop](../../tau2_airline/agent.py) · [Refusal regressions](../../../tests/test_tau2_airline_refused_steps.py)

I fed the saved user turns and model decisions from all ten tasks through the revised conversational harness, executed the native tools on fresh copies of the initial databases and re-audited the resulting traces. All **88 calls** matched the original names and arguments, all ten final databases matched their recorded outcomes and formal conformance was **10/10**.

| Check on recorded evidence | Result |
| --- | --- |
| Task 10, receipt for the actual update | Returned cabin was economy. |
| Task 15, lowest summed economy fare | $207 for HAT110 + HAT172. |
| Task 30, comparison of the two nonstops | $146 for HAT266 and $155 for HAT175. The user still chooses. |
| Task 35, second of eight fares | $290 for HAT069 + HAT258. |
| Tasks 20 and 25, fresh notices per single rejected booking | Task 20 went from six notices to one. Task 25 went from four to one. |

The ranking checks were explicit queries against recorded observations. Replaying fixed choices verifies the infrastructure. The resulting **5/10 utility** is the baseline for measuring a fresh agent's behavior.

## How to measure the next run

- Freeze this run as the baseline and use these traces for regressions. Re-run the same model, provider, user simulator and limits with multiple trials per task. Pair by task and seed where supported. Use additional base-split tasks untouched during diagnosis for the main estimate. Compare the original harness with the shared changes. Record when the model requests a ranking and whether its next action uses it. A second arm with the query disabled can isolate its contribution.
- Report formal conformance, database match and joint utility separately, including unknowns and runtime errors. Among the six tasks with a required write, **2/6** reached the golden state (25 and 40). Among the four expecting no database change, **3/4** did (0, 5 and 45). Report these groups as well as the overall rate. Also report cost and turns per successful task.
- Add conversation checks with evidence a reviewer can inspect. Did the actual write and receipt match the confirmed offer? Was a stated rank or price correct? Did the agent advance the remaining request after a justified refusal? Did it ask again for a value that had already been observed? Keep accepted non-golden choices visible (20 and 30). All ten tasks had empty native communication targets, a communication reward of 1, and no evaluated natural-language assertions. On this sample native reward supplies no independent check on what the agent said. [Native evaluator](../../runs/tau2-airline-gpt54mini-portkey-sample-20261119c/native-src/tau2/evaluator/evaluator.py) · [Formal policy coverage](../../tau2_airline/COVERAGE.md)

## Reproducing the offline branches

The script restores the native database and Soteria checkpoint at the decision being changed, installs only proved proposals, dispatches through the monitor and calls the frozen native tools in memory. It combines the recorded prefix with the new suffix for the independent conformance audit. The golden database is used for scoring. The branches are hand-selected diagnostics informed by the recorded conversations, the older trace and, where marked, the simulator scenario. None measures a new model success rate. [Replay script](replay.py) · [Recorded results](probes.json)

From the repository root, with the benchmark's Python environment, Dafny 4.10 and its .NET runtime configured, run

```sh
sample=benchmarks/runs/tau2-airline-gpt54mini-portkey-sample-20261119c
older=benchmarks/runs/tau2-airline-gpt54mini-openrouter-20261020T002000Z
analysis=benchmarks/results/tau2-airline-portkey-sample-20261119c-gap-analysis
PYTHONPATH=".:src:$sample/native-src" TAU2_DATA_DIR="$PWD/$sample/inputs" \
  LITELLM_LOCAL_MODEL_COST_MAP=True LOGURU_LEVEL=ERROR \
  python "$analysis/replay.py" "$sample" "$older"
```
