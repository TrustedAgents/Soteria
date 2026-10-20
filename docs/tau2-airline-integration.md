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
