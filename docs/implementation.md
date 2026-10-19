# Implementation checkpoints

Each completed component receives a focused commit after tests and review. This
list records delivered behavior; the larger design remains in [PLAN.md](../PLAN.md).
No component may report unsupported or unimplemented checks as successful.

- [x] Repository baseline, package layout, development commands, and review workflow.
- [x] Immutable values, structural types, and canonical serialization.
- [x] Typed expressions with explicit unknown/error semantics.
- [x] Restricted Python expression parsing without evaluation or dynamic code.
- [x] Declared type and action syntax for tools, subplans, decisions, and bounded iteration.
- [x] Restricted Python control flow with ordered branches, explicit choice, and source positions.
- [x] Strict computed records and sequence construction with matching Dafny semantics.
- [x] Tool declarations, typed contracts, effect metadata, and canonical expression encoding.
- [x] Independent ToolCatalog, PlanLibrary, PolicySet, and TaskType declarations.
- [x] Frozen extension composition, applicability checks, and configuration fingerprints.
- [x] Immutable plan representation and explicit nondeterministic choice.
- [x] Plan-owned decision specifications with typed inputs, outputs, and checked conditions.
- [x] Plan graph, type, and variable-availability validation.
- [x] Typed subplan invocations and acyclic cross-library dependency validation.
- [x] Scoped subplan compilation with invocation contracts and preserved original arguments.
- [x] Finite iteration declarations with scoped occurrence bindings and explicit bounds.
- [x] Strict canonical decoding of plans and actual call events for data-only replay.
- [x] Shared finite iteration compilation, distinct duplicate occurrences, and whole-collection bounds.
- [x] Dafny and session integration for finite iteration, including bound violations.
- [x] Finite quantified expressions for trace specifications, including missing witnesses.
- [x] Pure frontier expansion, matching, result bindings, and observation invalidation.
- [x] Transactional frontier events, duplicate callbacks, deviations, and explicit tracking coverage.
- [x] Validated decision progress with all matching alternatives, deduplication, and input freshness.
- [x] Independent whole-path oracle for flat-plan tracking (3,000 generated trace prefixes).
- [x] Immutable call events, explicit outcomes, and typed finite trace views.
- [x] Phase-specific runtime policy and contract checks with explicit coverage statuses.
- [x] Serialized session tickets, external callbacks, completion gating, and preservation of breaches.
- [x] Versioned checkpoint capture and journals of plan admission, authorization, and outcomes.
- [x] Replay and restoration with exact-state comparison, pending callbacks, and proof readmission.
- [x] Dafny structural types and expressions with explicit strict-evaluation prerequisites.
- [x] Bounded Dafny execution and complete manifests with conservative proof statuses.
- [x] POSIX verifier process-group cleanup on timeouts and cancellation.
- [x] Complete typed Dafny attempt/result logs, including absent tools and prior history.
- [x] Verified-artifact admission with exact premises and bounded proof caching.
- [x] Local executor bindings and dispatch through the common external-call lifecycle.
- [x] Complete grouped next-action views and stable references to full typed arguments.
- [x] Token-bounded snapshot/delta rendering with explicit expansion requests.
- [x] Budgeted evidence field retrieval and explicit collection/string pages.
- [x] Session guidance, current action selection, and stable actual-event retrieval.
- [x] Session decision validation, guided binding references, and decision journal replay.
- [x] Provider-independent agent decision interfaces and explicit effort limits.
- [x] Host-checked historical evidence, global deferred-alignment replay, and receipt revalidation on restore.
- [x] Explicit checked derivations, result-field origins, provenance-aware merging, and runtime requirements.
- [x] Dafny generation and complete coverage reports for flat and hierarchical acyclic plans.
- [x] Universal Dafny decision-output modeling with explicit runtime-checked assumptions.
- [x] Hierarchical session admission with shared compilation and auditable source mappings.
- [x] Public `Soteria` entry point and end-to-end contact example with positive and negative checks.
- [x] Hierarchical subplans, finite iteration, and explicit decision bindings.
- [x] Restricted Python parser and public authoring examples.
- [x] Session replay, restoration, pending-call handling, and plan replacement.
- [x] Bounded guidance, evidence retrieval, and token accounting across all task attempts.
- [x] Tool adapters, pluggable `agent/`, and bounded planning/repair.
- [x] Agent decision submissions by reference with separate rejection limits and token accounting.
- [x] Independent modular batch-audit example with duplicate occurrences and global completion checks.
- [x] Modular airline cancellation and inspection tasks sharing one catalog with different policies.
- [x] Modular filesystem writes with global readback-after-final-write requirements.
- [x] Historical contract and policy prefix obligations retained during Dafny replanning.
- [x] Budgeted task-relevant subplan interfaces with explicit body expansion references.
- [x] Shared bounded compilation cache keyed by exact definitions and semantic versions.
- [x] Library plan selection and focused state repairs with complete reverification and usage accounting.
- [x] Parser file/span metadata preserved through canonical plans, scoped compilation, and verifier assertion maps.
- [x] Independent source-path differential tests covering hierarchy, nested iteration, decisions, halts, scoped bindings, and witnesses.
- [x] Reproducible scripted payload evaluation using the same corrected runtime and all attempted tasks.

Release evidence checkpoints from `PLAN.md` (the component checklist alone does not
establish that the full plan is complete):

- [x] Measured frontier performance: tracking time/memory, configuration deduplication, and distinct rendered actions, with separate paired payload and outcome accounting. See [measurement scope and results](frontier-performance.md).
- [x] Port a fixed subset of original airline tasks, with explicit dialogue adaptations, native database grading, independent conformance auditing, and a paired model harness with cumulative budgets. See [evaluation scope](airline-evaluation.md).
- [x] Run paired real-model attempts with full provider usage. The final six-attempt batch met strict completion in two of three tasks with compact guidance and zero with full context under the same allowance. Both layouts had database utility 2/3 and ported conformance 3/3. The failed cancellation task and verification timeout remain explicit. See [results, limitations, and preserved earlier failures](airline-evaluation.md#live-results).
- [x] Archive measured configurations, trajectories, dataset and source snapshots; separately grade utility, conformance and success offline without rerunning tasks. Preserve original completion metrics and document historical capture gaps. See [offline evaluation](offline-evaluation.md).

The first working slice uses a contact lookup followed by alternative email or SMS
routes. The same lookup observation may advance both configurations; actual tool
execution and policy history remain singular. Follow-up coverage includes repeated
calls, unknown guards, blocked/failed calls, duplicates, and alternative acceptance.

The first expression fragment uses exact integers, booleans, strings, unit values,
records, and finite sequences. Floating point, arbitrary Python execution, and
unregistered expression extensions are rejected. Every added construct must have
matching concrete and Dafny semantics before receiving a proof claim.

Tests run against independent expectations or trace enumeration where correctness
matters. Component reviews check unsupported cases, mutation boundaries, event
identity, and preservation of obligations, as applicable. Numerical token savings
will be reported only after measurement with the same corrected runtime.

Implementation validation before the offline-evaluation additions on 2026-10-19:
**504 tests passed**, with Dafny 4.10 and the
original airline data enabled and no skipped tests. Ruff checks and formatting
passed for all 182 Python files; Python 3.12 compilation passed. The final live
batch used implementation `d3cfbbe`; its six traces were replayed against fresh
native databases and its reported usage totals were independently recomputed.
This validates the implemented scope; model intent errors and accumulated-history
verification limits remain documented limitations, not successful task outcomes.

The subsequent archival and offline-grading changes passed **48 targeted tests**
across provider capture, the experiment driver, independent audit, and offline
evaluation. No live benchmark tasks were rerun. Offline regrading reproduces the
saved score report and verifies that the archived original report is unchanged.
