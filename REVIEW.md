# Implementation review

Reviewed against [PLAN.md](PLAN.md) and [the paper](soteria-neurips-26.pdf) on 2026-11-14.
The reviewed tree is `cc16b04` plus the uncommitted review remediation described in
[docs/implementation.md](docs/implementation.md#review-remediation-2026-10-29).

This review asks one question: **does the refactor retain the functionality the
paper describes?** Implementation differences are expected and are not findings.
The original implementation in `~/anchor` is outdated and was used only as
historical context.

The enforcement core holds up. No new soundness defect was found in the code read
for this review. The eight findings below are capabilities the paper describes
that the refactor lacks or provides in a weaker form. Proposed fixes are in
[REVIEW_FIX_PLAN.md](REVIEW_FIX_PLAN.md).

The full suite passes: **797 tests, no failures, no skips**, in 529.93 seconds,
with Dafny 4.10 and the native airline dataset enabled. The suite does not
exercise the behaviours below. Ruff is not installed in the test environment and
was not run.

## Confirmed behaviour

These were reproduced through the public session API with the τ² airline catalog,
plan library, and 29 policies from `benchmarks/tau2_airline`, using real Dafny.

- **Paper Figure 7.** A cancellation plan that omits the flown-status check is not
  proved. The corrected plan, which checks `check_no_flown` and guards on its
  result, proves in about 7 seconds.
- **Runtime monitor.** A direct `cancel_reservation` is blocked before dispatch,
  both as an off-plan call under a verified plan and under an explicitly
  unverified plan. Missing evidence blocks rather than passes.
- **Worklist mode (paper Appendix A.4.1).** An unrelated read that is absent from
  the plan is authorized, recorded once, and leaves the plan position unchanged.
  The next planned call still advances.

The rejected plan was:

```python
def run() -> bool:
    r = tool("airline.get_reservation_details", reservation_id="EHGLP3")
    age = tool("airline.hours_difference", date_from=r.created_at, date_to="2024-05-15T15:00:00")
    if age >= 0 and age <= 86400:
        c = tool("airline.cancel_reservation", reservation_id="EHGLP3")
        return True
    return False
```

## Findings

| ID | Finding | Paper reference | Evidence |
| --- | --- | --- | --- |
| F1 | Verifier feedback is not targeted | §1, §2.4, Appendix B.1 | Reproduced |
| F2 | No partial verification | §1, §3 | Code |
| F3 | Proof latency far above the paper's | §4.1 | Saved run |
| F4 | Modular verification unavailable for airline | §2.4, §4.3, Appendix A.3.3 | Code |
| F5 | Halting is not an outcome | §2.3, Appendix A.2 | Reproduced |
| F6 | Write errors end the session | Appendix A.4.5 | Code, saved run |
| F7 | Plan language differences | §2.3, Appendix A.2, A.4.1, A.5.3 | Code |
| F8 | Evaluation scope | §4 | Repository contents |

### F1. Verifier feedback is not targeted

When any assertion fails, [runner.py, line 125](src/soteria/verification/dafny/runner.py#L125)
assigns the same status to every supported obligation. For the Figure 7 plan above,
all 106 obligations were reported `unknown` with the message "The complete
verification unit was not proved". The airline agent then returns the last 6,000
characters of raw Dafny output to the model
([bridge.py, line 89](benchmarks/tau2_airline/bridge.py#L89)). That text is an
expanded assertion over generated names such as `trace_results.f6[0].f1`.

The report already contains the mapping. Dafny reported one error at line 490.
Exactly one obligation lists that line: `tau2.cancel_no_flown_segments.spec`,
before-call. The assertion map places it at plan state `line_5_8_4`, which is
source line 5, the cancel call. None of this reaches the planner.

The paper's repair loop depends on diagnostics that name the failing
specification and suggest a fix. In the saved 50-task run, 34 of 224 verifications
failed on an assertion and three tasks ended at the repair limit.

### F2. No partial verification

Because proof status is all-or-nothing (F1), there is no per-specification split
into verified and unverified. The paper proceeds with the strongest partially
verified plan and surfaces the unverified specifications as warnings to the
executor. Here:

- [bridge.py, line 84](benchmarks/tau2_airline/bridge.py#L84) installs a plan only
  when the whole report is proved. Otherwise the agent retries until
  [agent.py, line 250](benchmarks/tau2_airline/agent.py#L250) raises.
- `install_unverified_plan` admits a plan as wholly unverified. Guidance carries a
  single `proof_applicable` flag and no list of unproved specifications.

### F3. Proof latency is far above the paper's

Measured from the saved journals of
`benchmarks/runs/tau2-airline-gpt54mini-openrouter-20261020T002000Z`:

| Verifications | Median | p75 | p90 | p99 | Over 8 s | Timed out at 60 s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 224 | 3.9 s | 8.5 s | 36.7 s | 60.3 s | 61 | 17 |

The paper reports a 99th-percentile planning time per turn below 8 seconds. Each
segment is proved against the complete session history
([plans.py, line 36](src/soteria/verification/dafny/plans.py#L36)), and every
policy is asserted at every call with quantifiers expanded over known-length
logs. [docs/airline-evaluation.md](docs/airline-evaluation.md#live-results)
already records verification growing from 2.6 to 45.7 seconds as history
accumulates. The paper's prototype checked less, so the two numbers are not a
like-for-like comparison. The latency still fails the paper's stated
user-facing bound.

### F4. Modular verification is unavailable for airline

[summaries.py, line 83](src/soteria/verification/summaries.py#L83) selects no
summaries when the task type has any applicable policy. The airline task type has
29, so every invocation is inlined. Summaries are also limited to read-only
children.

The plan library ([plans.py](benchmarks/tau2_airline/plans.py)) contains two
observation sub-plans, `inspect_reservation` and `search_route`. It has no
cancellation, modification, booking, or compensation procedures. The paper's
sub-plan result (65 of 68 planning turns verified with sub-plans, 38 of 60
without) depends on such procedures with verified contracts. In this port the
model writes every state-changing segment from scratch.

### F5. Halting is not an outcome

The paper defines halting terminals as "cannot proceed safely" and treats safe
denial as a legitimate result of a sub-plan. In the refactor:

- [tracker.py, line 206](src/soteria/guidance/tracker.py#L206) considers only
  accepting and integrity-error terminals. A configuration at a halting terminal
  produces no witness and no issue.
- `before_finish()` then reports `plan.acceptance` as pending with "No accepting
  execution is established". Guidance shows no actions and `finish_allowed` is
  false. This is indistinguishable from a plan that is still in progress.
- The reference agent has no stop reason for it. With a provider that answers
  `Finish` every turn, [runner.py, line 133](src/soteria/agent/runner.py#L133)
  ran all six permitted turns and returned `limit`, "Agent turn limit reached".

A parent plan also cannot react to a child halting. The paper's
`match invoke(...)` has a `case halted()` branch. Here
[compilation.py, line 224](src/soteria/language/compilation.py#L224) returns to
the caller only from an accepting child state. A child halt becomes a halt of the
whole compiled plan.

`PLAN.md` lists safe refusal as a separate outcome from plan acceptance, policy
conformance, and utility. It is not represented in `Completion`.

### F6. Write errors end the session

`Session._uncertain` and `Session._breaches` are only ever appended to
([session.py, line 587](src/soteria/runtime/session.py#L587) and line 578). No
method clears them. Once an uncertain write is recorded, every later write is
blocked ([line 463](src/soteria/runtime/session.py#L463)) and completion is
denied ([line 679](src/soteria/runtime/session.py#L679)). The check message says
the session "requires reconciliation", but `reconcile_history` does not touch
uncertain effects and no other reconciliation API exists.

The airline bridge marks every native error on a write tool as uncertain
([bridge.py, line 131](benchmarks/tau2_airline/bridge.py#L131)) and then raises
([line 145](benchmarks/tau2_airline/bridge.py#L145)). An ordinary validation
error from the environment therefore ends the task. One of the 50 saved tasks
ended this way.

The paper's EXEC-FAIL rule feeds the error back and leaves the executor at the
same state to retry. Treating a partial write conservatively is defensible. The
gap is that the host has no way to resolve it.

### F7. Plan language differences

These are differences in what can be expressed, listed for a decision rather
than as defects.

- **Syntax.** Plans are structured Python (`if`/`elif`/`else`, `return`,
  `halt()`, `with choose()`), compiled to states. The paper's `@state` and
  `goto` form is not accepted by the parser. The typed representation still has
  explicit states and transitions.
- **Types.** [types.py, line 11](src/soteria/language/types.py#L11) has `bool`,
  `int`, `string`, and unit. The paper's DSL also has `float` and `dict`. The
  airline port works around this with integer cents and seconds.
- **Iteration.** `ForEach` ([plans.py, line 81](src/soteria/language/plans.py#L81))
  has no `when=` filter and iterates a registered sub-plan, not a tool.
- **Strict mode.** The core has no switch for the paper's strict plan-enforcement
  mode. A session always permits off-plan calls that pass the monitor. The
  airline agent is strict in practice because the model can only select plan
  actions; it has no form for proposing an arbitrary call.
- **Specification phases.** Phases are declared by hand and default to all three
  ([policies.py, line 29](src/soteria/interfaces/policies.py#L29)). The paper
  classifies safety and liveness from the formula's shape. A liveness formula
  left at the default would be evaluated before its own triggering call and
  block it. Nothing checks that the declared phases suit the formula.
- **Planning without a plan.** `before_call` rejects every call until a plan is
  installed ([session.py, line 445](src/soteria/runtime/session.py#L445)). The
  paper's executor falls back to its own reasoning under the monitor.

### F8. Evaluation scope

Only τ² airline is ported. There is no τ² retail port, no Toolathon port, no
baseline (No Guardrail, NeMo, AgentSpec, ABC), and no auto-formalizer. None of
the paper's Table 2 comparisons or the Table 3 ablation can be reproduced from
this repository.

## Saved 50-task airline run

Aggregated from the per-task `evaluation.json`, `result.json`, and
`journal.jsonl` files of the `20261020T002000Z` run (GPT-5.4-mini for agent and
user). Task 1 was inherited as an interrupted attempt and has no evaluation
file, so 49 tasks are graded.

| Measure | This run | Paper, GPT-5.4-mini |
| --- | ---: | ---: |
| Utility | 28 / 50 (56%) | 60% |
| Success (utility and conformance) | 28 / 50 (56%) | 60% |
| Conformance in the run's own evaluation | 48 conformant, 1 unknown | 100% |

Ten tasks ended with an error instead of a completed conversation:

| Count | Cause |
| ---: | --- |
| 4 | Token allowance exhausted |
| 3 | Plan repair/retrieval limit reached |
| 2 | Repeated identical invalid model decision |
| 1 | Uncertain write (F6) |

The 56% figure appears nowhere in the documentation. The later
[route re-audit](benchmarks/results/tau2-route-reaudit-20261029/manifest.json)
reports 50 conformant, one violated, and one unknown across 52 journals under
the corrected itinerary rule.

## Notes on recorded evidence

- **Uncommitted work.** The review remediation, 39 modified and 33 untracked
  paths, is uncommitted on top of `cc16b04`. This includes the modules for
  residual guidance, static lineage, reachability, and summaries, and their tests.
- **Duplicated calls in the Anchor audit.** Anchor's saved traces replay the
  prior history each time a new sub-goal starts. In
  `conv_airline_openai_gpt-5.4-mini_retry8.json`, all 10 runs with more than one
  sub-goal begin with an immediately repeated prefix; task 37 has 50 trace steps
  for roughly ten real calls. The "9,258 successful-call observations" in
  [docs/tau2-airline-integration.md](docs/tau2-airline-integration.md#sanity-check-against-anchor-conversational-traces)
  count these replays as separate calls. The per-run pass and fail grades may be
  unaffected, but the observation count is inflated and the audit text should say
  so.
- **Anchor is not a baseline for static checking.** Its Dafny backend verified
  the Figure 7 plan with all 29 specifications reported as passing, because a
  specification whose witness action is absent from the plan is skipped rather
  than failed.

## Coverage of this review

Read in full: `language/plans.py`, `parser.py`, `compilation.py`,
`validation.py`; `verification/dafny/plans.py`, `runner.py`, `reports.py`;
`runtime/session.py`, `checks.py`, `trace.py`, `events.py`;
`guidance/machine.py`, `tracker.py`, `controller.py`; `agent/runner.py`,
`protocol.py`; `interfaces/policies.py`; and the airline `agent.py`,
`bridge.py`, `plans.py`, with the first third of `policies.py`.

Not read line by line: guidance rendering, options, residual, and retrieval;
checkpoints and replay; the provenance graph and evidence resolver; the Dafny
expression, trace, and lineage encoders; reachability and summary internals;
the verification service and caches; the three-task airline study under
`benchmarks/airline`. Their documented behaviour was taken from
[docs/semantics.md](docs/semantics.md) and the passing tests.

## Previous review, 2026-10-28

The earlier review used the identifiers below. Their remediation is recorded in
[docs/implementation.md](docs/implementation.md#review-remediation-2026-10-29)
and was not re-audited here beyond the passing suite.

| ID | Earlier finding |
| --- | --- |
| C1 | Airline route-preservation policy permitted an unrelated route |
| C2 | Dafny proved plans that runtime freshness rules made impossible to follow |
| C3 | An unrelated call could suspend every viable plan path |
| C4 | Guidance could offer an action whose reference was then rejected |
| P1 | Exponential Dafny source expansion at joins |
| P2 | Exponential provenance expression growth |
| P3 | Repeated full-history policy checking |
| P4 | Proof-cache lookup after generation, and serialized verification |
| A1 | Sub-plans always inlined; no contract summaries |
| A2 | No static value-flow verification |
| A3 | No residual worklist or remaining-goal view |
| A4 | Graph reachability only; no semantic reachability check |

A1 is addressed only for read-only children in policy-free task types, which is
why F4 remains open for the airline domain.
