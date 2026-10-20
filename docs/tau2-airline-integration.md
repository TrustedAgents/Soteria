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
| Modification | Refresh reservation details after any attempted modification, including a failed/uncertain write. Basic economy allows cabin-only changes with unchanged flights. Cabin changes require unflown evidence. |
| Payment | Use the observed owner's payment types, exact cent balances, and count entries. Refresh profiles after any balance-changing attempt, conservatively across users. Repeated gift-card/certificate IDs are rejected to prevent aggregate overspending. |
| Compensation | Link user, reservation, dated segment, status, and amount: $100 per passenger for cancellation, $50 for delay. |
| Transfer/status | Retain required reservation context; match owners and dated segments. Check each observed reservation's flights before transfer. |

The formal set does **not** establish natural-language confirmation, covered
insurance reasons, customer intent, or every airline-policy requirement. These
remain agent instructions and separately auditable conversation evidence. Report
the result as **29-specification conformance**, not complete natural-language
policy compliance. This strengthened port is not an exact reproduction of the
prototype's weaker formal rules.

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
