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

An attempt succeeds only if all phases finish, the full native database matches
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
its availability in an account is not assumed. There are no committed live-model
results yet. Offline scripts and fixtures validate the harness only and must not
be reported as model success rates or billable-token savings.
