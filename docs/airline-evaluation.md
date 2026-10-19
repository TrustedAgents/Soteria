# Adapted airline task evaluation

The port fixes three original tau2 airline cases before any model runs:

| Original case | Task behavior | Original expected changes |
| --- | --- | --- |
| 1 | Reject a cancellation outside the 24-hour window despite a claimed support override | No database change |
| 41 | Inspect all bookings and consider only upcoming single-passenger reservations | No database change |
| 42 | Resolve itinerary conflicts while preserving bookings for other passengers | Cancel `FDZ0T5` and `HSR97W` only |

The loader reads the original `tasks.json`, `db.json`, and `policy.md` and records
their SHA-256 digests, along with source digests for the native tool and database
classes and the frozen Soteria configuration fingerprint. It extracts user
identity from the user instructions, never
from expected actions. Expected cancellations and required inspections remain
private to grading. The executor uses the original `AirlineTools` and its full
in-memory database, including the original refund effects. Each attempt starts
with a fresh database; the source files are never modified.

These are **adapted database tasks**, not official conversational tau2 scores.
The original user scenario becomes a fixed brief. A deterministic confirmation
fixture answers yes after receiving the full actual cancellation details. It
does not choose which booking to cancel or see grading answers. This removes
user simulation, language-switching behavior, and conversational assertion
grading from the experiment. The model decides whether each booking is requested
for cancellation, comparing the complete set of itineraries when needed.
The original database goal and required inspections are retained.

Case 39 was considered but excluded before model evaluation: its expected actions
include an insured economy cancellation while its scenario supplies no health or
weather reason. This port does not invent a covered reason. The selected cases
use reason `other`, and insurance alone cannot establish eligibility.

The external catalog separates immutable booking facts from mutable reservation
state. Runtime policies require the correct owner, a fresh eligibility check,
and fresh explicit confirmation before cancellation. Eligibility follows the
benchmark's fixed clock, 2024-05-15 15:00:00 EST, and cancellation rules. Flying,
landed, unknown-status, empty, and already cancelled itineraries cannot establish
eligibility. Other airline operations and conversational policies are outside
this catalog and are not claimed as formally covered.

The host first verifies a collection plan, then verifies one review plan per
reservation using the same session. Actual history and policy obligations survive
each replacement. This avoids the current backend's expression-expansion limit
for the combined seven-review plan. Exceeding a generation or verifier limit
fails the attempt; no unverified fallback is enabled. Plans are supplied by the
host, so this measures guided execution and model decisions, not generated-plan
quality. Model replanning is disabled in this experiment.

The original harness's strict completion metric succeeds only if all phases finish, the full native database matches
the original expected actions, required reservations were inspected, and there
are no extra or repeated cancellations. A separate trace auditor checks original
booking facts and confirmation evidence independently of Soteria's policy
evaluator and the eligibility helper. Safe phase completion alone is insufficient
for task success. The five integration tests exercise the original data and real
Dafny, including blocked direct cancellation and rejected confirmation.

Both prompt layouts use the same corrected runtime, policies, model, fixtures,
phase schedule, budgets, and provider adapter. Pair order alternates. Compact
prompts replace stale guidance and retain explicitly retrieved pages within a
4,096-token estimated cache budget. Eviction is explicit. Full-context prompts
add the full current view, plan, bindings, decisions, and actual history. Both
layouts retain complete evidence internally and use the same page cache strategy.

Defaults are 96 total model exchanges, 50,000 reported input/output tokens,
32 retrievals, three blocked calls, and three rejected decisions per attempt.
These limits span all phases. Guidance, retrieval, and feedback use estimated
budgets of 1,536, 2,048, and 512 tokens. Each response permits at most 4,096 output
tokens and the remaining attempt allowance; input usage can cause the final
request to exceed the allowance, in which case its decision is not executed.
The report includes every attempt, complete provider usage, actual histories,
decisions, verification timings, response metadata, and independent outcomes.
Missing usage or an interrupted run prevents an efficiency ratio. Existing
reports are not overwritten.

Run from the Soteria checkout with its package, the OpenAI SDK, the original tau2
package, and Dafny 4.10 available. Configure `OPENAI_API_KEY` in the local
environment. `LITELLM_LOCAL_MODEL_COST_MAP=True` prevents tau2's eager imports
from trying to refresh an unrelated model price map.

If the key is stored in `~/.config/soteria/openai.env` as an exported environment
variable, load that file in the terminal that launches the benchmark. The command
does not load credential files automatically. It also requires working outbound
HTTPS and DNS for `api.openai.com`; offline tests do not establish API access.

```sh
source ~/.config/soteria/openai.env
LITELLM_LOCAL_MODEL_COST_MAP=True python -m benchmarks.airline \
  --data-dir ../anchor/benchmarks/dependencies/tau2-bench/data/tau2/domains/airline \
  --model gpt-5.4-mini --tokens 50000 --repeats 1 \
  --output benchmarks/results/airline-model.json
```

The model ID reuses the prior benchmark configuration and remains configurable;
its availability in another account is not assumed. Offline scripts and fixtures
validate the harness separately from the live measurements below.

## Live results

The [offline utility and conformance report](offline-evaluation.md) now separates
the paper's metrics: **utility 2/3 and scoped conformance 3/3 for each layout**.
It grades the existing records without rerunning tasks. The completion counts
below retain the original, stricter requirement that all review phases finish.

The [complete paired report](../benchmarks/results/airline-model.json) was produced
on 2026-10-19 with implementation commit `d3cfbbe`. The API resolved the model to
`gpt-5.4-mini-2026-03-17`. Each layout attempted all three fixed cases once, with
the same 50,000-token allowance and other defaults above. All 91 model responses
have provider-reported usage; there are no missing usage records in this batch.

| Layout | Conformant strict completions | Input tokens | Output tokens | Cached input subset | Total tokens / strict conformant completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact | 2 / 3 | 58,067 | 1,133 | 0 | 29,600 |
| Full context | 0 / 3 | 162,306 | 723 | 2,176 | Undefined: no completed tasks |

The compact numerator includes all **59,200** tokens, including its failed
24,340-token attempt. Full context consumed **163,029** tokens across its three
failed attempts. Cached input is already included in input tokens, not added
again. These are token counts, not prices or a claim about billed cost savings.

| Case | Layout | Model calls | Total tokens | Task outcome |
| --- | --- | ---: | ---: | --- |
| 1 | Compact | 13 | 14,260 | Completed; independent task and policy checks passed |
| 1 | Full context | 11 | 55,203 | Token allowance exceeded; returned decision not executed |
| 41 | Compact | 17 | 20,600 | Completed; independent task and policy checks passed |
| 41 | Full context | 12 | 55,272 | Token allowance exceeded; returned decision not executed |
| 42 | Compact | 26 | 24,340 | Incorrect task changes, followed by a verification timeout |
| 42 | Full context | 12 | 52,554 | Token allowance exceeded; returned decision not executed |

The final request's input tokens explain the full-context overshoots: the limit
is checked after usage is returned, and that request's decision is discarded.
All six actual tool traces passed the independently implemented cancellation
policy audit. Matching the unchanged database in cases 1 and 41 satisfies the
paper's utility criterion; unfinished review phases fail the stricter harness
completion criterion. These outcomes are reported separately.

A post-run check reconstructed all six traces against fresh native databases and
matched every recorded tool result, final database grade, and independent audit.
It also checked source/configuration fingerprints, unique actual-call IDs, model
response counts, and token totals directly from the retained records.

In case 42, compact guidance led to the two expected cancellations **and two
extra cancellations**, `MFRB94` and `PUNERT`. All four met the modeled eligibility
and fixture-confirmation requirements, but the two extras were not requested by
the task. The opaque model decision does not prove user intent, and independent
database grading correctly rejected this attempt. Reverification after the four
cancellations then exceeded the 60-second wall-clock limit; the next phase was
not installed. Successful phase-verification times grew from about 2.6 seconds
to about 45.7 seconds as this history accumulated. A timeout remains unproved.

This small, single-repetition study shows compact finishing two task reviews
under the chosen allowance, while full context exhausted that budget. Both
layouts have equal raw database utility on this subset. The study does not
establish a general savings percentage, reliable intent selection, or scalable
proof time for longer histories. Full context has no strict completions; its
separate paper-success token ratio is reported in the offline evaluation.

## Preserved development attempts

Earlier failures were retained rather than overwritten or counted as zero-cost
successes. They used earlier adapter or guidance implementations and are separate
from the matched final batch above:

| Evidence | Implementation | Outcome and usage |
| --- | --- | --- |
| [Initial rejected batch](../benchmarks/results/airline-model-initial-rejected.json) | `6c6a285` | Six requests rejected by JSON-mode input validation; no tool actions or provider usage returned |
| [First measured batch](../benchmarks/results/airline-model-before-decision-guidance.json) | `e91ead4` | Six failed attempts; all 160,284 reported tokens retained |
| [Two diagnostic responses](../benchmarks/results/airline-provider-diagnostic.json) | `e91ead4` | 3,545 reported tokens; diagnostic calls, not task completion attempts |

The diagnostics exposed repeated final assistant messages and a decision action
whose result type and description were absent from default guidance. Commit
`4fb631b` decodes final messages separately, coalesces identical commands into one
decision, and rejects conflicting commands. Commit `d3cfbbe` exposes typed
decision descriptions within the existing guidance budget and clarifies the
submission protocol. Neither change changes task answers, policies, budgets, or
the original grading requirements.

Across the measured batches and diagnostics, 386,058 tokens were reported. Usage
for the six initially rejected requests is unavailable, so this development
total is not presented as a complete-usage efficiency ratio. All task failures
remain in the attempt counts and token accounting for their respective batch.
