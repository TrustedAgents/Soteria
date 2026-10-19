# Plan selection, repair, and caching

`session.retrieve("plans", budget=...)` returns task-relevant plan interfaces and
their transitive subplan interfaces. Each includes its typed inputs, output,
contract, dependency IDs, and `plan:<id>` body reference. Bodies are expanded only
when requested. `plan-interface:<id>`, `tool:<id>`, `policies`, and `policy:<id>`
provide budgeted access to pinned declarations. An index that exceeds the budget
returns an explicit expansion requirement; callers can select fields or pages.
Descriptions selected for prompts never change the enforced policy set.

The optional agent accepts `SelectPlan(plan_id, bindings)` in addition to
`Replan(plan, bindings)`. Selection still verifies the registered body against the
current task, inputs, history, and every applicable policy. Registration and a
declared plan contract do not establish proof authority.

For focused repair, return `RepairPlan(PlanPatch(base_fingerprint, states))` after
selecting or submitting a candidate. The patch replaces only the named existing
states in that exact candidate. It preserves other states, variables, signatures,
and contracts. A stale fingerprint, duplicate state, or unknown state is rejected.
Use a full `Replan` when new variables, states, or interfaces are needed.
Edited states lose their prior source-span metadata rather than attributing newly
supplied code to an old source location.

Every patched candidate undergoes complete structural validation and verification
before admission. The agent's shared planning/repair budget counts attempts,
including rejected patches; model usage remains charged. Verification feedback
includes the candidate fingerprint, a stable candidate reference, obligation
identities/phases/lines, and a reference for the full generated source and source
map. These payloads use the same explicit budgeted retrieval as other feedback.
Parsed plans retain filename and start/end positions through canonical encoding;
the verifier's assertion map leads to scoped source states and their spans.
Generated boundaries and hand-built states without locations remain explicitly
unlocated. Source metadata is included in artifact identity so cached diagnostics
cannot refer to an earlier file layout.
Checks of earlier history prefixes map separately to their original call IDs,
indices, and phases; they are not attributed to a source line in the new candidate.
Failed verification does not install the candidate unless the host explicitly
enabled the structurally valid unverified-guidance path.

Compilation is shared between verification and session admission through a bounded
cache keyed by the entire candidate, configuration content, language/compiler
versions, and expansion bound. Only immutable compiled structure is reused; every
installation creates new progress. Proof caching separately includes the task,
inputs, actual history, backend version, program, and all resolved obligations.
Only complete proofs are cached, so failures and timeouts remain retryable.
