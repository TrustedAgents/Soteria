# Review of the Soteria refactor with live τ² runs

**A strong planner shows where the harness, not the model, loses tasks.** Opus 5.5 ran 10 tasks that GPT-5.4 mini or Gemini 3 Flash had failed. It passed 6 under the same harness, data and guidance. Two losses came from the harness: a feedback gap on re-authentication (retail 58) and the token budget (airline 21). Two came from the benchmark: a simulated customer's wording (retail 54) and an ambiguous gold (airline 44). None of the 10 shows a model-capability failure. On a fixed set of 33 retail tasks, reading the records a result names before the planner decides raised GPT-5.4 mini from 2 to 7 of 25 target tasks. [Summary](summary.json) · [Arms by task](arms.json)

| Measure | Result |
| --- | ---: |
| Opus 5.5, tasks failed by a smaller model | 6/10 passed; 2 harness, 2 benchmark, 0 capability |
| Gemini 3 Flash, mixed sample | 10/25 passed; 6 ended in the repair limit |
| GPT-5.4 mini, 25 tasks where the planner asked instead of reading | control 2, records listed 5/21, records prefetched 7 |
| Same, 8 tasks that passed in the original run | control 5, records listed 4, records prefetched 6 |
| GPT-5.4 mini, 9 tasks changing items of several products in one write | baseline 0, with the new procedures 4 |
| Unproved proposals, all saved runs | GPT-5.4 mini 21/1216, Gemini 33/122, Opus 11/50 |
| …of which a repeated identity lookup | 3, 18, 11 |
| Spend, runs and replays | $19.15 (Opus $12.70 at assumed prices) |

## Findings

1. **A repeated lookup in a plan fails a rule over results, and the feedback did not say so.** Stronger planners write each write segment self-contained, so it starts with the identity lookup again, as the retail procedures do. Every one of Opus's 11 unproved proposals and 18 of Gemini's 33 failed the single-user rule this way. The verifier is right: a call's result is unknown until the call is made, and a guard after the call cannot remove the event it adds. The planner was told only the rule and line 2. On retail 58, Opus guarded the result, re-read everything and resubmitted 7 times, then ran out of tokens. It had already found the gold exchange, quoted it, and the customer had confirmed it. [Task 58 journal](../../runs/tau2-retail-opus55-baseline-b-20261204/tasks/58/journal.jsonl)

   *Changed:* `failure_diagnostics` now takes the session history. When a policy failure is located at a call whose constant arguments match a successful recorded call, the entry carries `repeats_event` and says to use that event's result. Replaying the exact request with only that added, Opus dropped the re-authentication in 3 of 3 samples. Two of the plans proved against the task's 7 recorded events; the third had an unreachable trailing `return True`, which the parser names. In the live run, with the old feedback, it had kept the re-authentication in 7 of 7 repairs. [Replay](summary.json) · [Implementation](../../../src/soteria/verification/reports.py)

2. **Procedures and direct plans are held to different standards across the history.** A plan proposed by `plan_id` is admitted from its certificate, which is proved from an empty trace; the session history is not part of that check. The retail procedures re-authenticate on every invocation and are admitted after an earlier authentication, with the cross-call rule left to the monitor. A direct segment doing the same is verified against the history and rejected. In the replay above, GPT-5.4 mini and Gemini avoided the rejection by switching to the procedure. The retail baseline found the same boundary from the other side: its finding 4 shows a parent that invokes a certified child fails this rule. Closing the admission gap alone would reject every retail procedure after an authentication. [Admission](../../../src/soteria/verification/summaries.py) · [Retail baseline, finding 4](../tau2-retail-portkey-full-20261125/README.md)

3. **Reading the records a result names helps more than listing them.** The control (the baseline harness) passed 2 of the 25 tasks on which the original run's planner asked the customer for what the records held. Listing the unread records in the worklist made 5 of 21 pass; the planner often left the list unread for many prompts (17 on task 2). Having the host read them first, in a verified segment, passed 7 of 25. This needs no domain code beyond the catalog's declared references: a profile's order IDs lead to `get_order_details`, a lookup's user ID to `get_user_details`. Prefetch fired twice in every task and every segment proved. Against the control it gained 6 targets (4, 51, 85, 86, 87, 90) and lost 1 (27, a wrong boot variant). The 8 control tasks moved both ways: it gained 7, 8 and 16, and lost 6 (a written item ID that differs from the quoted one) and 13 (the customer asked to return the item its scenario keeps). With one trial per task, the exact McNemar test gives p ≈ 0.13 on the targets. On the 21 targets all three arms ran, prefetch also cost less: $0.97 against $1.04 for the control and $1.29 with the list alone. [Arms](arms.json) · [References](../../tau2_retail/catalog.py)

4. **The token allowance falls hardest on stronger models and on cached prompts.** One planner request is the 30–37 KB system prompt plus up to 28 KB of state. That is about 8.6k tokens for GPT-5.4 mini, 16k for Gemini and 12–21k for Opus. Each records check or message review replays the whole prompt: on airline 21, Opus spent 167k tokens on 8 planner calls and 72k on 3 reviews, and stopped mid-change. The allowance counts cached tokens in full. On GPT-5.4 mini's retail task 90, 163k of its 230k prompt tokens were cached. Portkey reports no cached tokens for Opus. No single part of the system prompt is large: tool schemas take 10.8 KB, the native policy about 7 KB, the procedure catalog about 7 KB, the working method about 8 KB and the formal rules 2.5 KB. A worker also stops after three consecutive task errors, and a TokenLimit counts as one; that ended both records workers four tasks early.

5. **Gemini 3 Flash does not keep to the decision protocol.** All 6 of its runtime errors followed the repair limit. The final request, which allows only a message, got another plan, a rank, or a JSON list of decisions back; one list contained the message.

6. **The benchmark's own noise is large.** Of the 4 Opus losses, 2 are the benchmark's own. On the 8 control tasks, each run once per arm, two arms disagreed on 3 to 5 tasks. A comparison of harness changes needs paired arms on fixed tasks, as here, and several trials before a difference of one or two tasks means anything.

7. **Item changes across products now pass.** An order's items can be modified or exchanged once, so a change to items of several products must be one write. The retail library could make it for one product only, and the retail baseline passed 0 of the 9 tasks that need more. The library now has `modify_order_items_N_products` and `exchange_order_N_products` for N from 2 to 4. Each reads its N products as separate calls and certifies for every input in 6 to 11 s. A `foreach` over the products proved a concrete use but did not certify: after the loop's paths join, the verifier no longer knows which product reads the trace holds. One procedure for 1 to 3 products exceeded the 30 s certification limit. GPT-5.4 mini, with prefetch, then passed 4 of the 9 tasks: 0 (two products), 20 (four), 21 (two) and 37 (three). Every proposal of a new procedure proved. The other five failed for other reasons:
   - task 36 quoted "cheapest" variants that cost more;
   - task 58 missed the available 9-bar variant that Opus found;
   - task 98 confused which order held which item;
   - task 99 used a payment method the customer's instructions left ambiguous;
   - task 100 wrote the two-product change exactly as the gold, then ran out of tokens before a separate return. Its native tool returned the second item at the first item's price, and the planner reported that correctly.

   [Run 1](../../runs/tau2-retail-gpt54mini-products-w1-20261204) · [Run 2](../../runs/tau2-retail-gpt54mini-products-w2-20261204) · [Procedures](../../tau2_retail/plans.py)

## Changes in this review

Code under `src/soteria` is general; what is shaped by τ² customer service stays in the τ² harness. The planner principles, the two message checks and the evidence window moved out of `soteria.agent.prompting` into `benchmarks/tau2_airline/prompting.py`. The declared references are catalog data. None of the changes alters what is proved or accepted.

- **Verifier feedback:** a failed precondition is restated over the call's own arguments (`at_call`), with advice to test it before the call. A policy failure at a repeated call names the recorded event.
- **Decision protocol:** replies wrapped in one code fence, or following a sentence, are read. Text after the object is still rejected, which Claude-family models needed. Writing a tool, a plan or a decision in the wrong form names the right form. An unknown `plan_id` is a clear error. A retrieve or rank path that does not exist says what is there. A JSON list of decisions and an empty message are rejected with a reason. A repeated identical invalid decision ends the repairs, and a final request asks for a message instead of the task raising at once.
- **Evidence:** `unread_records` lists records named by results in `Session.history` and not yet read, from `RecordReference` declarations. `--prefetch-records` has the host read them in a verified segment when no action is pending.
- **Runner:** `--user-model` runs the customer on its own transport and usage, and HTTP 429 is retried after the provider's stated wait.
- **Retail plan library:** six procedures change items of 2, 3 or 4 products in one write; the planner instructions say when to use them.

Tests: 983 passed and 229 skipped without Dafny. With Dafny 4.10, all 108 tests in the modules these changes touch pass, including the new Dafny-backed retail test. The unit tests include the rejection cases: other arguments, a failed recorded call, a computed argument, no history.

## Proposals

| | Proposal | Evidence | Verdict |
| --- | --- | --- | --- |
| A | **Stable reads, then admit `plan_id` against the history.** A tool declares that equal arguments, with no intervening write to the resource groups it reads (`Effects`), return an equal result. The verifier assumes it for a repeated call; the runtime checks the actual result against the recorded one and treats a difference as a breach. With that, a procedure invocation can be checked against the history at one Dafny run per proposal. | Findings 1–2 | Recommended. Needs a `BACKEND_VERSION` bump and differential tests |
| B | **Budget a task by uncached input and output, or by cost, and exclude review replays.** | Finding 4 | Changes comparability with reported runs; your decision |
| C | **Prefetch referenced records by default** and move it into `soteria.agent`, where the reference agent can use it. | Finding 3 | Recommended after a second trial of the two arms |
| D | **Replace the model's records check with the deterministic unread-records trigger.** With the receipt review it takes about 23% of retail tokens, and it has corrupted correct messages (retail 82, 84, 32, 21; airline 42). | Finding 3 | Recommended together with C |
| E | **A retail procedure for item changes across several products in one write** (plan library only). | 0/9 cross-product tasks in the retail baseline | Done: 4/9, finding 7 |
| F | **Retry transient 5xx provider errors** as 429 is retried, and do not count TokenLimit toward a worker's stop rule. | Airline 29 lost to a 503; finding 4 | Recommended |
| G | **When the final message-only request gets anything else, take a message from a list reply, or end the turn with a fixed host notice.** | Finding 5 | Needs design: a host-authored notice speaks for the agent |
| H | **Bind consent to the quoted terms** (airline 10, 12, 34 approved writes without the price). | Earlier triage | Not yet: needs message content in the trace |

## Runs

All runs used Portkey, sub-plans, message review and no temperature, with GPT-5.4 mini as the customer unless noted. The control arm ran the committed harness (`5879ac92`) with only compatibility commits for this run's options. The Opus runs used the same baseline, so they measure the harness as committed. Opus ran as one sequential worker, because its route allows 250k uncached input tokens per minute.

| Run | Tasks | Passed | Cost |
| --- | ---: | ---: | ---: |
| [Opus 5.5 retail](../../runs/tau2-retail-opus55-baseline-b-20261204) | 0, 18, 20, 54, 58 | 3 | $5.50 |
| [Opus 5.5 airline](../../runs/tau2-airline-opus55-baseline-b-20261204) | 16, 21, 23, 37, 44 | 3 | $5.32 |
| [Gemini 3 Flash airline](../../runs/tau2-airline-gemini3flash-a-20261204) | 7 | 5 | $0.30 |
| [Gemini 3 Flash retail a](../../runs/tau2-retail-gemini3flash-a-20261204), [b](../../runs/tau2-retail-gemini3flash-b-20261204) | 18 | 5 | $0.88 |
| [GPT-5.4 mini control](../../runs/tau2-retail-gpt54mini-control-w1-20261204) (2 workers) | 33 | 7 | $1.54 |
| [GPT-5.4 mini records listed](../../runs/tau2-retail-gpt54mini-records-w1-20261204) (2 workers) | 29 | 9 | $1.61 |
| [GPT-5.4 mini records prefetched](../../runs/tau2-retail-gpt54mini-prefetch-w1-20261204) (2 workers) | 33 | 13 | $1.52 |
| [GPT-5.4 mini, multi-product procedures](../../runs/tau2-retail-gpt54mini-products-w1-20261204) (2 workers) | 9 | 4 | $0.51 |

The 25 target tasks are those on which the retail baseline's planner asked the customer for a fact its records held. The 8 control tasks passed in that run. Costs use the repository's GPT-5.4 mini rates. Gemini ($0.50 / $0.05 / $3.00 per million) and Opus ($5 / $0.50 / $25) rates are assumptions. Two first Opus attempts, $1.55, failed on prose before the JSON and on rate limits; they led to the reply and retry changes above.

To reproduce an arm, prepare from this checkout and execute from the frozen source:

```sh
python -m benchmarks.tau2_airline.run "$RUN" --prepare --domain retail --provider portkey \
  --model gpt-5.4-mini --user-model gpt-5.4-mini --tasks 2,3,4,27 \
  --subplans --review --no-temperature --uncommitted --prefetch-records
(cd "$RUN/source" && PYTHONPATH=src:../native-src python -m benchmarks.tau2_airline.run .. \
  --execute --key-file "$PORTKEY_SETTINGS")
```
