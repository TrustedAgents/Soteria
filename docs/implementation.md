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

## Review remediation, 2026-10-29

The four correctness findings in `REVIEW.md` were valid. C1 was a runtime policy
bypass; C2 overstated the static progress guarantee while runtime correctly blocked
stale evidence. C3 and C4 affected tracking and usable guidance. The performance
findings were also reproducible. A1–A4 were capability gaps: body inlining was not
inherently unsound, and the previous static provenance limitation was explicitly
reported. The paper's empirical benchmark claims were not independently validated.

| Finding | Delivered behavior and remaining scope |
| --- | --- |
| C1 | Ordered, dated native itinerary evidence; exact outbound/return matching for modifications and booking; unchanged-flight exemption; stronger requested-result checks; native unrelated-route regression and corrected saved audits. |
| C2 | Ghost observation availability/dependencies match runtime write ordering, wildcard effects, transitive locals, original contract snapshots, decisions and returns; stale plans cannot obtain full admission. |
| C3 | Possible-next-action indexing traverses pure edges only and stops at the first observable action; impossible alignments remain deviations. |
| C4 | Offered recipes preflight through authorization resolution; safe Boolean/empty-quantifier reductions preserve eager errors and source distinctions. |
| P1 | Shared verification blocks avoid exponential suffix expansion; small policy graphs retain bounded path specialization for solver performance. |
| P2 | Versioned topological derivation graphs preserve sharing in evaluation, lineage and serialization; invalid graphs are rejected. |
| P3 | Cached applicability/schema/dependencies, no-policy fast path, incremental validated trace rows, conservative formula reuse, and bounded per-expression immutable binding validation; arbitrary affected formulas still use full evaluation. |
| P4 | Premise-keyed generation/proof caches, same-key coordination, bounded concurrent verification, retry/cancellation cleanup and preserved receipt identity. |
| A1 | Opt-in universal certified summaries for read-only children in policy-free contexts; writing/opaque/unproved/cross-boundary cases retain exact inlining. |
| A2 | Static per-occurrence/result-field lineage for direct copies, constant projections and allowed scalar transformations, including branches and child returns; unsupported lineage fragments remain explicit. |
| A3 | Shared residual graph, live/deferred configuration roots, hierarchy/iteration references, and deterministic remaining task/postcondition/completion requirements. |
| A4 | Separate existential reachability and proved-absence checks with concrete or parameterized scope; strict admission can require the coverage alongside universal safety/nonblocking. |

Checkpoint format is now `soteria.session.v5`; incompatible older checkpoints are
rejected explicitly. Legacy evidence recipe encodings remain readable. Backend,
policy and projection versions prevent reuse of incompatible proof/evidence claims.

[Scaling measurements](../benchmarks/results/review-scaling.json) are generated by
`python -m benchmarks.review_scaling`. The 12-state diamond now uses approximately
2.7 KB of generated source instead of the review's 1.21 MB, and 128 states remain
approximately 25 KB. Twelve doubling updates serialize to approximately 2.2 KB
instead of 373 KB. A no-policy check consumes no history, and 500 incremental
prefixes validate 500 rows rather than 125,250. Timings are local observations,
not CI thresholds or solver-speed guarantees.

[Corrected native audits](../benchmarks/results/tau2-route-reaudit-20261029/manifest.json)
cover 52 saved journals without changing original evidence or evaluation files.
They report 50 conformant, one violated, and one unknown. Task 24 in the second
saved run changes from conformant to violated because its round-trip booking does
not match a complete eligible itinerary. The unresolved partial-write case remains
unknown. These are corrected audits of archived evidence, not new model runs.

Validation on 2026-10-29 used Python 3.13.9, Dafny
`4.10.0+f24efae13647804624723de981bb5c95ea83e177`, and the original native airline
dataset. The full run passed **747 tests with no skips** in 527.76 seconds. A final
programmatic legacy-audit output guard was checked separately in the four-test
audit suite, including two new preservation regressions; all four passed. Thus the
suite at that point had **749 passing distinct cases**, 155 more than the reviewed
594-case baseline. No live model calls were made. Ruff checking, formatting, and
`git diff --check` passed. Frozen benchmark source archives are explicitly excluded
from formatting/linting, preserving their evidence hashes.

The full run used:

```sh
SOTERIA_DAFNY=/home/mikedh/dafny/dafny/dafny \
SOTERIA_TAU2_DATA=/home/mikedh/tau2-bench/data/tau2/domains/airline \
/home/mikedh/anchor-venv/bin/python -B -m pytest \
  -p no:cacheprovider --capture=sys -q
```

The final localized follow-up was `python -B -m pytest -p no:cacheprovider
--capture=sys -q tests/test_tau2_airline_audit.py`. Both missing destinations and
explicit aliases for the original `evaluation.json` are rejected for v1 re-audits;
a separate corrected report leaves the original report and journal unchanged.

The subsequent [Anchor conversational-trace sanity check](tau2-airline-integration.md#sanity-check-against-anchor-conversational-traces)
audited 1,701 saved run instances and 9,258 successful-call observations across
22 primary files, with a preserved 100-run backup checked separately. It found
1,164 passing saved projections and 537 current-specification violations, with
zero disagreements in 1,701 trace-end comparisons against the stateless checker.
Input files remain unchanged. These grades are scoped to the saved successful
calls; omitted failed executions and stricter route-witness requirements prevent
treating them as complete natural-language compliance or original benchmark scores.

This corpus exposed redundant whole-binding schema validation inside nested
quantifiers. A bounded, per-evaluation memo now reuses successful checks only for
canonical immutable records and types, preserving every predicate, eager error,
mutable input read, and evaluation boundary. New regressions cover the adapter,
eight exact saved traces, and memo semantics against the uncached evaluator. The
follow-up full suite passed **797 tests with no skips** in 531.91 seconds, adding
48 cases to the 749-case revision above. Ruff and whitespace checks pass.
