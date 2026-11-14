# Full conversational τ²-airline integration

This extends the refactored Soteria, independently of the three-case cancellation
study. The target run is all 50 tasks in the original airline base split, one
trial per task, using `openai/gpt-5.4-mini` through OpenRouter for both the agent
and the native τ² user simulator. Temperature is 0, reasoning effort is low,
and the conversation limit is 100 steps. No prototype Soteria runtime is imported.

Implementation components, committed separately as they become usable:

1. Application-owned tool schemas and exact normalized observations for native
   airline tools. Keep complete native responses in the trajectory. Represent
   money as exact integer cents and time intervals as integer seconds where
   specifications need arithmetic; reject unrepresentable values.
2. Translate the 29 prototype specification entries into refactored policy
   definitions, with explicit coverage and differences from the original rules.
   Test positive and violating traces, including matching reservation/user IDs,
   payment limits, stale evidence, and partial/failed tool outcomes.
3. A plan-guided conversational agent using Soteria's public session APIs,
   reusable plan interfaces, bounded structured plan proposals, real Dafny
   verification, and external execution tickets. Native tool calls execute once
   through the τ² environment; actual history survives conversation turns and
   plan replacements. Unsupported or unproved plans cannot execute.
4. OpenRouter transport and a resumable full-suite runner with incremental
   request/response and trajectory recording, source/data/configuration snapshots,
   full usage accounting, and separate utility/conformance/success metrics.
5. Offline integration checks and representative real-Dafny contract/policy tests,
   then launch the full run. The first live task belongs to the saved full run;
   do not discard it as a smoke test or rerun successful tasks.

Benchmark policies and native state remain outside Soteria's core. Changes to
the typed language require concrete/Dafny semantic parity and regression tests.
Natural-language user intent and confirmation must not be represented as proved
facts merely because the model asserts them. Original benchmark goldens remain
available only to evaluation, never the acting agent.

The new run must preserve enough evidence to regrade offline: original tasks and
initial state, full actual tool inputs and outputs, final database states, native
τ² simulation messages/reward details, normalized Soteria history and checkpoints,
all model requests/responses including failed requests, verification reports and
submitted plans, model parameters, dependency versions, and source hashes. API
credentials stay outside every artifact. Failed/interrupted attempts remain
visible; resumption skips completed attempts and never retries silently.

## Formal coverage and deliberate differences

`benchmarks/tau2_airline/policies.py` retains all 29 named entries from the
prototype. Two original payment-membership entries overlap and remain separately
reported for traceability. Compared with the prototype:

| Area | Refactored rule |
| --- | --- |
| Cancellation | Match reservation IDs and complete dated flight lists; reject flying/unknown statuses. Eligibility uses exact integer seconds within 24 hours, business, insurance, or an observed airline cancellation. |
| Modification | Refresh reservation details after any attempted modification, including a failed/uncertain write. Match each changed outbound/return leg to a complete ordered dated search itinerary. Preserve unchanged legs and the one-way/round-trip structure. Basic economy allows cabin-only changes with unchanged flights. Cabin changes require unflown evidence. |
| Booking | Match the complete requested flight list to searched outbound and, for round trips, return itineraries; reject mixed alternatives, omitted segments, wrong dates, and duplicate dated flights. |
| Payment | Use the observed owner's payment types, exact cent balances, and count entries. Refresh profiles after any balance-changing attempt, conservatively across users. Repeated gift-card/certificate IDs are rejected to prevent aggregate overspending. |
| Compensation | Link user, reservation, dated segment, status, and amount: $100 per passenger for cancellation, $50 for delay. |
| Transfer/status | Retain required reservation context; match owners and dated segments. Check each observed reservation's flights before transfer. |

The formal set does **not** establish natural-language confirmation, covered
insurance reasons, customer intent, or every airline-policy requirement. These
remain agent instructions and separately auditable conversation evidence. Report
the result as **29-specification conformance**, not complete natural-language
policy compliance. This strengthened port is not an exact reproduction of the
prototype's weaker formal rules.

The version-2 catalog retains native call arguments as `{flight_number, date}`
and stores observed itineraries separately. Each itinerary retains its ordered
segments, endpoints, actual dates (including overnight connections), and exact
argument projection. Native normalization rejects disconnected, duplicate, or
inconsistent reservation routes; search contracts validate the projection and
endpoints. Booking and flight-update postconditions also require the actual
returned flight list to equal the requested list. The route predicate is the
same trace-language expression for runtime authorization, completion, offline
auditing, and Dafny verification. A reverse-direction search alone cannot
authorize reversing a one-way reservation.

The [2026-10-29 re-audit manifest](../benchmarks/results/tau2-route-reaudit-20261029/manifest.json)
records 52 preserved native journals checked against these rules: 50 conformant,
one violation, and one unknown from an unresolved partial write. Task 24 in the
`20261020T002000Z` run was previously marked conformant; its round-trip booking
fails the corrected itinerary rule. New reports preserve the original journals,
evaluations, and utility scores. Legacy projection comparison is explicit and
checks the historical host representation against raw native replies; current
policy evaluation uses newly reconstructed version-2 observations.

Plans are incremental conversation segments. Reusable observation subplans gather
reservation and route evidence. Every proposed segment is verified against the
entire actual history; the host then executes uniquely enabled steps without an
extra model call. Alternative enabled actions require explicit selection. The
model does not need to reproduce a completed plan or full worklist each turn.

## Running and preserving evidence

Use Python 3.12 or newer with native `tau2`, `httpx`, and Dafny 4.10 installed.
The existing `/home/mikedh/anchor-venv/bin/python` environment has the native
dependencies. `PYTHONPATH=src` selects the refactored package. The runner reads
`OPENROUTER_API_KEY`, falling back to `providers.openrouter.api_key` in the local
Anchor settings file. Credentials and request headers are never archived.

After committing the implementation, prepare a new immutable run:

```sh
PYTHONPATH=src /home/mikedh/anchor-venv/bin/python -m benchmarks.tau2_airline.run benchmarks/runs/RUN_ID --prepare
```

Run from `benchmarks/runs/RUN_ID/source` using its frozen code and native package:

```sh
PYTHONPATH=src:../native-src /home/mikedh/anchor-venv/bin/python -m benchmarks.tau2_airline.run .. --execute
```

The defaults select all 50 original base tasks, one trial, GPT-5.4-mini for both
participants, temperature 0, low reasoning, 100 conversation steps, at most eight
repairs/retrievals per agent turn, 60 seconds per proof, and a 250,000 reported-token
allowance shared by agent and user per task. A conservative prompt-size gate can
stop requests before that allowance is exhausted. Each response is capped at 4,096
output tokens. HTTP errors stop the batch; three consecutive task exceptions also
stop it. These limits and the exact source revision are in `configuration.json`.

The same execute command resumes **unstarted tasks only**. Every existing task
directory is skipped, including failures and interrupted attempts. There are no
automatic HTTP retries or task retries. A process lock prevents duplicate workers.

Each task directory contains the native simulation, raw trajectory, final and
golden databases, usage, verification reports, checkpoints, and a durable journal
with exact model request/response bodies for both participants. The initial
database is recorded after native task initialization. `manifest.json` hashes
the frozen Soteria/native source, original data, and public configuration.

Regrade a saved task without model calls or tool execution:

```sh
PYTHONPATH=src /home/mikedh/anchor-venv/bin/python -m benchmarks.tau2_airline.evaluate benchmarks/runs/RUN_ID/tasks/0
```

The offline audit reconstructs evidence from native wire messages and compares
it with the host's recorded outcomes. It checks each actual before/after boundary,
tool contracts, and all 29 formal specifications. Missing evidence or unresolved
partial effects yield unknown conformance. Rejected proposals are not actual
violations. Utility is actual-final-database agreement with the native golden
database; it is not gated by conformance or termination. Success requires both
utility and conformance. The separate native `ALL` reward retains the benchmark's
communication checks and premature-termination behavior. No natural-language LLM
judge is invoked. No-op tasks can have database utility even after an incomplete
conversation, so retain native reward and termination alongside these metrics.

If a live adapter defect requires a code fix, prepare a **new** frozen run with
`--continue-from benchmarks/runs/PREVIOUS_RUN`. This copies every previously started
attempt and records its original source revision and manifest in
`inherited-attempts.json`. Execution skips those tasks and starts only untouched
ones. The resulting collection spans implementation revisions: report the cohorts
separately, retain failures/interruption costs, and do not describe it as a uniform
50-task run on the final revision. The original frozen run remains unchanged.

Creating a `STOP` file in an active run directory stops it at the next task boundary.
The initial database and every write outcome now also update an atomic database
snapshot, so an interrupted conversation retains its last observed state. Offline
utility stays unknown when the last attempted write is newer than that snapshot.

## Sanity check against Anchor conversational traces

The [conversational audit](../benchmarks/results/anchor-conversational-audit-20261029.json)
checks all 22 primary JSON reports under
`~/anchor/benchmarks/tau2-bench/results/conversational/airline-gpt-5.4-mini/`:
1,701 saved run instances and 9,258 successful-call observations. It includes
every run in the repeat and pass@k files, without selecting a best run. These
instances include duplicate traces; the primary retry8 file also contains two
saved task-7 runs with the same recorded run index. The report retains their
separate positions. The preserved `.json.orig_with_task44_violation` file is
checked separately and excluded from the primary denominator; 99 of its 100
runs duplicate the corresponding primary file.

The primary reports contain **1,164 conformant saved projections and 537 with
definite current-specification violations**. The validator checked 20,217
before-call, after-call, and finish boundaries. All 1,701 trace-end comparisons
agree with the stateless checker. Compared with stored grades, 241 previously
passing runs fail the current rules and two previously failing runs pass the
unchanged-flight exemption. The separate backup has 77 passing and 23 violating
runs, including the preserved task-44 violation.

Forty-one violating runs also contain 57 unrepresentable results, principally
corrupted reservation itineraries. Their later policy evidence remains unknown;
the failing overall grade is justified by an earlier established violation.
Thus the zero wholly unclassified runs do not imply complete evidence for every
call. All 23 input-file hashes and 84 evaluator-source hashes were verified after
the audit. The final full test run passed **797 tests with no skips** in
531.91 seconds, including 48 new regressions from this follow-up. Ruff lint and
format checks also pass.

For the six reports directly in the source directory, passing saved-trace counts
are below. The old and current formal rules differ, so these are diagnostic
comparisons, not a reproduction of the original benchmark rankings.

| Source cohort | Saved runs | Original passing | Current passing |
| --- | ---: | ---: | ---: |
| No guardrail | 50 | 32 | 21 |
| NeMo | 50 | 38 | 35 |
| AgentSpec | 50 | 42 | 34 |
| AgentAssert | 50 | 45 | 37 |
| Soteria retry8 | 51 | 51 | 44 |
| Soteria retry8 monitor | 50 | 50 | 39 |

`benchmarks.tau2_airline.conversational` adapts the saved format to the current
validator without importing the old implementation or executing any tool. It
removes serializer type tags, projects the old helpers' full reservation-flight
arguments to flight-number/date pairs, and adapts numeric calculator results.
The audit checks preconditions and policies before normalizing each output, so
a malformed result cannot hide an already established call-boundary violation.
Unrepresentable results remain invalid evidence. The saved corpus report uses
`--differential finish`: the incremental validator checks every before-call,
after-call, and finish boundary, and its final checks are compared with the
independent stateless checker for every trace. The regression fixtures compare
all boundaries using `--differential` (equivalently `--differential all`). An
exhaustive corpus-wide stateless replay was stopped while processing the long
monitor traces; repeated nested schema checks made it substantially slower.
No completed all-boundary stateless comparison is claimed for the full corpus.
Source-file hashes and evaluator-source hashes
are recorded and checked for changes during evaluation; output cannot overwrite
an existing file or be placed inside the input directory.
Diagnostics identify the first failing saved call. Their `occurrences` count
repeated blocking check results across boundaries, not distinct violating calls.

The producers omit errored executions, including potentially partial writes.
Consequently `saved_trace_conformance` applies only to the recorded successful
calls; `full_execution_conformance` remains unknown for passing projections.
Host tickets, original wire messages, final databases, and implementation
equivalence of the old helpers cannot be checked from these files. In particular,
the old `check_no_flown` accepts more statuses than the current helper. Recorded
utility and rewards are retained, not recomputed: the old `utility` field already
combines database match with its original conformance grade.

Eight exact source traces are retained in
[`tests/fixtures/tau2_conversational_cases.json`](../tests/fixtures/tau2_conversational_cases.json),
with source hashes and independently checked expectations. They cover passing
user lookup, compensation, and booking; a round trip with both flights going in
the same direction; stale evidence after a write; and the archived task-44
transfer without reservation context. The latter fails at saved call 6.
An additional unchanged-flight update passes the current exemption but was
rejected by the legacy rule, which unnecessarily required a route search.

The long traces also exposed redundant structural validation: every reference to
the same immutable results record rescanned its nested values. The evaluator now
keeps a bounded, per-expression memo of successful checks for canonical immutable
records and types. It retains eager predicate evaluation and errors; mutable
inputs and subclasses remain uncached. Seventeen regressions compare the cached
and uncached paths and cover those boundaries. A local 64-element nested-quantifier
diagnostic improved from approximately 913 ms to 41 ms with the same result;
this is an observed timing, not a CI threshold. Nested quantified rules can still
be expensive, particularly when repeated at every history prefix.

The seventh case records a conservative policy restriction, rather than an
incorrect physical route: Soteria pass@3, task 15, run position 1, call 8 changes
ATL→ORD→PHL using valid flights observed in two separate direct-flight searches.
The current route specification requires a complete observed leg, so this case
fails only `tau2.modify_flights_same_origin_dest.spec`. Such a rejection must not
be described as proof that the actual origin or destination changed. Supporting
composition would require a different witness rule, including connection
chronology; simple membership in a flattened set of searched flights is unsafe.

Reproduce the audit with Python 3.12 or newer and an unused output path:

```sh
PYTHONPATH=src python -m benchmarks.tau2_airline.conversational \
  "$HOME/anchor/benchmarks/tau2-bench/results/conversational/airline-gpt-5.4-mini" \
  --output /tmp/anchor-conversational-audit.json \
  --differential finish \
  --backup "$HOME/anchor/benchmarks/tau2-bench/results/conversational/airline-gpt-5.4-mini/pass@2/conv_airline_openai_gpt-5.4-mini_retry3_pass2.json.orig_with_task44_violation"
```
