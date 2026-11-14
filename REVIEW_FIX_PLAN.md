# Review assessment and fix plan

Written on 2026-11-14 for the findings in [REVIEW.md](REVIEW.md), against the
working tree based on `cc16b04`, [PLAN.md](PLAN.md), and
[soteria-neurips-26.pdf](soteria-neurips-26.pdf).

This document proposes fixes; it does not implement them. The findings are
missing or weakened paper functionality, not unsound enforcement. No fix below
may weaken runtime checks, accept stale evidence, or report an unproved
obligation as proved.

| ID | Finding | Kind | Priority |
| --- | --- | --- | --- |
| F1 | Verifier feedback is not targeted | Small change; data already exists | P1 |
| F2 | No partial verification | Feature, depends on F1 | P2 |
| F3 | Proof latency | Verification scalability | P1 |
| F4 | Modular verification unavailable for airline | Feature and library content | P2 |
| F5 | Halting is not an outcome | Missing outcome in the public contract | P1 |
| F6 | Write errors end the session | Missing host API | P2 |
| F7 | Plan language differences | Decisions for the owner | Decide first |
| F8 | Evaluation scope | Porting work | After F1, F3, F5 |

## F1. Targeted verifier feedback

**Verdict: confirmed by reproduction.** The failing Dafny line already resolves
to one obligation and one plan state through `Obligation.lines` and the
`assertions` source map. [runner.py, line 125](src/soteria/verification/dafny/runner.py#L125)
discards that and marks every obligation `unknown`.

**Fix.**

1. Parse the reported error locations from the verifier output. Attach each to
   the obligations whose `lines` contain it, and to the source state and span
   from the existing maps. Add this as a separate `failures` field on the report.
2. Keep `ProofStatus` conservative. An obligation with a reported failing
   assertion stays `unknown`, not `disproved`: no counterexample was validated.
   Obligations without a reported failure also stay `unknown`. Dafny stops at an
   error limit per method and assumes a failed assertion afterwards, so absence
   of an error is not a proof. Proving the remainder is F2.
3. Return a compact diagnostic to planners: specification ID, the policy's
   human-readable rule, checking phase, and the source line of the call or guard.
   Send raw Dafny text only on request, through the existing budgeted retrieval.
4. Use the same structure in `soteria.agent` feedback and in the airline bridge,
   replacing `diagnostics[-6000:]`.

**Acceptance.** The Figure 7 plan in `REVIEW.md` yields exactly one failure
naming `tau2.cancel_no_flown_segments.spec`, before-call, at source line 5.
Cover a failed guard-coverage obligation, a tool precondition, a freshness
obligation, a plan postcondition, a history-prefix failure with no source
location, several simultaneous failures, a timeout with no locations, and an
error on a line that maps to no obligation. No obligation becomes `proved` or
`disproved` through this change. Extend `test_dafny_reports.py` and
`test_agent_repairs.py`.

## F2. Partial verification

**Verdict: real feature gap.** The paper proceeds with the strongest partially
verified plan and warns the executor about unverified specifications. The
refactor has only full proof or wholly unverified admission.

**Fix.** Split the single verification unit so individual policy obligations can
be established independently, for example one proof unit per specification with
the others assumed only where that is sound, or repeated verification with
failed assertions removed and reported. Record which obligations are proved in
the artifact. Add an explicit admission policy stating which obligation kinds
must be proved before a plan may guide execution. Contracts, nonblocking,
freshness, and integrity should remain mandatory; policy obligations are the
candidates for deferral to the monitor. Expose the unproved specifications in
guidance so a host can warn the executor. Keep `proof_applicable` scoped to what
was proved.

The design question to settle first is what "strongest" means when two
candidates prove different subsets.

**Acceptance.** A plan with one unprovable policy and otherwise valid structure
is admitted only under the explicit policy, with that specification listed as
unverified and still enforced at runtime. A plan failing a mandatory obligation
is never admitted this way. Checkpoint and replay preserve the admitted subset.

## F3. Proof latency

**Verdict: confirmed from saved evidence.** 61 of 224 verifications exceeded
8 seconds and 17 timed out at 60 seconds.

**Fix, in order of expected return.**

1. Measure first. Record per-proof generated size, number of expanded quantifier
   terms, history length, and solver time, so the dominant term is known before
   changing the encoding.
2. Stop re-proving settled history. A committed prefix has concrete, already
   checked outcomes. Carry its policy state forward as established facts instead
   of asserting every history boundary again in each new segment.
3. Assert a policy at a call only when the call can affect it. The dependency
   sets already computed for `PolicyChecker` identify which logs a formula reads.
   A formula that reads no log the pending call appends to cannot change value
   at that call.
4. Revisit known-length log expansion for long histories, where a quantified
   form with the right triggers may be cheaper than full expansion.
5. Apply F4, so repeated procedures are proved once.

**Acceptance.** Replaying the proposals saved in the 50-task run's journals
gives the same proved and unproved verdicts, apart from former timeouts, with a
materially lower p90 and no new timeouts. State the measured numbers; do not
set a CI timing threshold. Real-Dafny tests still reject an unsafe enabled
branch and a missing existential witness.

## F4. Modular verification for policy-bearing task types

**Verdict: real feature gap for the benchmark domain.** Summaries are disabled
whenever any policy applies ([summaries.py, line 83](src/soteria/verification/summaries.py#L83)),
and the airline library has no procedure sub-plans.

**Fix.**

1. Define what a summary may promise about the trace. A child summary should
   state which tools it may call, with which argument relations, and which trace
   facts it establishes on return. A parent may then discharge a policy over the
   child's calls from the summary. Policies the summary cannot discharge keep
   inlining, as today.
2. Extend certification to writing children with declared effects and freshness
   consequences.
3. Add verified procedure sub-plans to the airline library: cancellation, flight
   change, baggage and passenger updates, one-way and round-trip booking, and
   compensation, each with a contract.

Step 3 has value without steps 1 and 2. Inlined procedures still give the model
a smaller plan to write, which is the paper's main reported effect.

**Acceptance.** A parent that invokes a certified writing child twice verifies
without re-proving the child body, and an applicable policy over the child's
calls is either discharged from the summary or reported as inlined. Changed or
unproved children are never assumed. Measure verified-turn rate and first-attempt
rate with and without the procedure library on the same tasks.

## F5. Halting as an outcome

**Verdict: confirmed by reproduction.** A halted plan is reported as pending and
the reference agent runs to its turn limit.

**Fix.**

1. Report halting configurations from `FrontierTracker.completion()` and add a
   distinct field to `Completion`, separate from `plan_accepted`. A halt is
   established only when every live configuration is at a halting terminal and
   none is deferred. Policy conformance and outstanding obligations are still
   checked: a halt after a write that needs a readback is not a clean refusal.
2. Add a stop reason to the reference agent and a field in guidance, so a host
   can end the turn and tell the user the request was denied.
3. Allow halt reasons on the terminal, as integrity errors already have, so the
   host can report why.
4. Let a parent handle a child halt. Add an optional halted continuation to
   `Invoke`, compiled as an edge from the child's halting terminals to the
   caller's handler. Without a handler the present behaviour stays. Dafny must
   verify the handler path with no return binding available.

**Acceptance.** The halting reproduction in `REVIEW.md` reports a halted outcome
on the first turn with policies satisfied and no accepting witness. Mixed
frontiers, where one alternative halts and another can still proceed, are not
reported as halted. A parent with a handler continues; one without halts.
Checkpoint and replay preserve the outcome.

## F6. Recovery from uncertain writes

**Verdict: confirmed.** The latch is deliberate; the missing piece is a way out.

**Fix.**

1. Add a host API that resolves a recorded uncertain effect with evidence:
   either the write did not happen, or it did with a stated result. Model it on
   `HistoricalEvidenceChecker`: a trusted, versioned host interface, journaled,
   idempotent, and revalidated on restore. Resolution changes the recorded
   outcome's interpretation for future checks; it never deletes the attempt.
2. Keep contract and policy breaches permanent. Those record an actual
   violation, not missing knowledge.
3. In the airline bridge, classify native errors. The bridge's own comment says
   native writes can mutate part of the database before raising. Audit each
   native write tool to find which error paths precede any mutation. Only
   errors that can follow a partial mutation need to be uncertain; the rest are
   failed attempts the model can react to. This audit has not been done.

**Acceptance.** After a resolved uncertain write, a later write is authorized
and completion is possible. An unresolved one still blocks both. A fabricated
resolution without checker support is rejected. For the bridge, each native
write tool has a test showing which error paths leave the database unchanged.

## F7. Plan language decisions

These need a decision before any work. Each is listed with the consequence of
leaving it.

| Difference | If left as is |
| --- | --- |
| Structured Python instead of `@state`/`goto` | Paper plans and figures cannot be loaded directly. A small front end to the existing state representation would close this. |
| No `float` or `dict` | Domains must encode money and maps as integers and sequences of records, as the airline port does. Retail and Toolathon ports (F8) will show whether that is tolerable. |
| No `when=` filter on iteration | Filtering must happen inside the body sub-plan. |
| No strict enforcement switch | Hosts obtain strictness by exposing only plan actions. A session flag that rejects non-matching calls would make it a stated guarantee. |
| Hand-declared specification phases | A wrongly phased liveness rule blocks its own trigger. A configuration-time check that a before-call formula does not require a later event would catch the common case. |
| No calls before a plan is installed | Planning failure leaves the agent unable to act. Decide whether monitor-only operation is in scope. |

## F8. Evaluation scope

**Verdict: outside the current implementation.** Reproducing the paper's
comparison needs the τ² retail port (36 specifications), the Toolathon port
(43), the four baselines on the same runtime, and the ablation switches.

Do F1, F3, and F5 first. They affect repair success, timeouts, and denial tasks,
and so would change any measured numbers. Add the 56% airline result and its
ten error cases to the documentation now, since they are already measured.

## Delivery sequence

1. **F1 and F5.** Both are contained changes with reproductions in hand, and
   both affect agent outcomes directly.
2. **F3 measurement, then history carry-forward and call-relevant assertions.**
3. **F6 bridge classification**, then the host resolution API.
4. **F4 procedure library**, then policy-aware summaries. Follow with **F2**,
   which builds on F1's attribution and F4's unit structure.
5. **F7 decisions**, then **F8** ports on the improved runtime.
6. **Evidence.** Run the full suite with Dafny 4.10 and the native dataset.
   Rerun the airline benchmark as a new frozen run; keep the existing run
   unchanged. Correct the Anchor audit text about duplicated trace steps.
   Commit the outstanding remediation separately from new work.

## Validation performed for this assessment

- Full suite: 797 passed, no skips, 529.93 seconds, with:

  ```sh
  SOTERIA_DAFNY=/home/mikedh/dafny/dafny/dafny \
  SOTERIA_TAU2_DATA=/home/mikedh/tau2-bench/data/tau2/domains/airline \
  /home/mikedh/anchor-venv/bin/python -B -m pytest \
    -p no:cacheprovider --capture=sys -q -x
  ```

- F1 and the confirmed behaviours were reproduced with real Dafny
  `4.10` through `make_engine()` from `benchmarks/tau2_airline/bridge.py`, using
  `session.verify`, `install_plan`, `install_unverified_plan`, `before_call`,
  and `after_call` with fabricated tool results that satisfy the catalog schemas.
- F5 used an unverified plan ending in `halt()`, one recorded lookup, and
  `soteria.agent.Agent` with a provider that always answers `Finish`.
- F3 and the run summary were computed from the saved `20261020T002000Z`
  journals. No model calls were made and no saved evidence was modified.
- F2, F4, F6, and F7 rest on reading the cited code, not on a reproduction.

The reproduction scripts were temporary and are not in the repository. Turning
the F1 and F5 cases into regression tests is the first step of their fixes.
