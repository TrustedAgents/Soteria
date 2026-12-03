# Integrating with a host

A host is the program that owns the agent and executes its tool calls. It must
route every relevant call through the session and honor refusals; Soteria cannot
check a call it never sees.

## The engine

```python
engine = Soteria(
    tools=(AppTools(),), plans=(AppPlans(),), policies=(AppPolicies(),),
    task_types=(TASK,),
    executor=None,                 # or a ToolExecutor such as CallableExecutor
    dafny=None,                    # DafnyRunner; default uses SOTERIA_DAFNY or PATH
)
engine.prepare(TASK.id, context)  # optional: certify the plan library up front
session = engine.start_session(task_type=TASK.id, context=context)
```

Other options: `frontier_limit` (tracked configurations, default 1024),
`proof_cache_size`, `expansion_limit` (Dafny term expansion, default 4096),
`historical_checker` (see [evidence](evidence.md)), `modular_verification`,
`trace_contracts`, and `reachability_scope` (`"concrete_session"` or
`"parameterized_inputs"` to also require that every authored state is reachable).

## Admitting a plan

```python
artifact = session.verify(plan, inputs)        # PlanArtifact with a VerificationReport
session.install_plan(artifact, inputs)         # requires a complete proof
```

`install_plan` rejects an artifact that is unproved, from another session or
engine, or stale: one whose configuration, plan, task, inputs, context, history,
language or backend premises no longer match. Receipts are process-local; a proof
cannot be imported from serialized data.

`session.install_unverified_plan(plan, inputs)` is the explicit alternative for a
structurally valid plan without a proof. Runtime enforcement is identical; the
session makes no static claim and `proof_applicable` is false.

Installing a new plan keeps the full actual history and any breaches; only plan
progress starts over.

## Mediating calls

```python
authorization = session.before_call(CallRequest(call_id, tool_id, arguments))
if authorization.allowed:
    outcome = host_execute(authorization.ticket.request)   # dispatch this exact request
    feedback = session.after_call(authorization.ticket, outcome)
else:
    report(authorization.checks)                            # why it was refused
```

- `before_call` checks argument types, the tool's `requires`, and every policy at
  `BEFORE_CALL` with the proposed attempt added tentatively. A ticket binds the
  session, the exact request, the history position and the plan revision.
- Dispatch `ticket.request`, not your own copy: when arguments are derived from
  evidence the session computes them.
- Report the outcome as `ToolOutcome(OutcomeStatus.SUCCESS, result)`, `FAILED`
  (a known failure with no effect), `UNCERTAIN` (an exception, timeout or
  cancellation: effects may exist) or `INVALID` (a result that cannot be
  represented).
- `after_call` records the event, checks the result type, `ensures`, and policies
  at `AFTER_CALL`, and advances the plan. A duplicate identical callback returns
  the original feedback; a conflicting one is an error.

Only one call may be pending. After an uncertain write, further writes and
completion are blocked; reads that policies permit are still allowed. Nothing is
retried automatically.

`CallRequest.alignment` is `Alignment.AUTO` (match the call to the plan if it fits)
or `Alignment.OFF_PLAN` (an intentional deviation; still checked against policies).

### Local execution

With an executor configured, `engine.execute(session, request)` runs the same
hooks: authorize, dispatch, record. `CallableExecutor(tools, {tool_id: function})`
binds functions by tool ID; every declared tool needs exactly one function. A
function receives a mutable copy of the arguments; its return value is frozen. An
ordinary exception becomes `UNCERTAIN`; raise `ToolFailed` only for a known failure.

## Guidance and retrieval

```python
guidance = session.guidance(budget=1024, cursor=previous_cursor)
request = session.action_request(action_id, call_id, guidance.cursor)
```

Guidance lists the actions the plan allows next, grouped by tool and complete
arguments, each with a short ID. `action_request` turns an ID back into a full
`CallRequest`, so an agent never retypes large arguments; the request still needs
`before_call`. Decision actions are submitted with `session.decision_binding(...)`
and `session.record_decision(binding)`.

Everything rendered fits the budget. Pass `TokenBudget(maximum, count=tokenizer)`
for exact counting; the default estimate is `ceil(UTF-8 bytes / 4)`. What does not
fit becomes an explicit reference and `needs_expansion` is set; nothing is dropped
silently. A cursor names the exact prior rendering, so the next call can return a
delta; an unknown cursor gets a fresh snapshot.

`session.retrieve(reference, budget, cursor=..., path=(...), offset=..., limit=...)`
expands a reference by field path or page. Useful references:

| Reference | Content |
| --- | --- |
| `event:<call_id>` | a recorded call and its outcome; valid across plan replacement |
| `binding:<id>`, `decision:<id>` | a recorded decision; a decision specification in the current plan |
| `task` | the task context |
| `residual` | the future plan graph from every live configuration |
| `remaining` | outstanding completion requirements |
| `plans`, `plan:<id>`, `plan-interface:<id>` | plan library views for planners |
| `tool:<id>`, `policies`, `policy:<id>` | declarations |

## Completion

```python
completion = session.before_finish()
if completion.allowed: ...        # report the task as complete
elif completion.halt_allowed: ... # the plan refused to proceed, and nothing else is outstanding
```

`Completion` separates `plan_accepted` (some tracked path reached an accepting
state with its postcondition) from `policies_satisfied`, and lists every check.
`allowed` also requires that no check blocks: a pending call, a breach or an
uncertain write. `halted_at` and `halt_reasons` describe a halt; `path_issues`
lists paths rejected for integrity errors. Report success only when `allowed`.

## Checkpoints

`session.checkpoint()` captures the complete session state as immutable versioned
data. `engine.restore_session(checkpoint, task_type=...)` rebuilds it through the
normal admission and call hooks, verified admissions included, and compares the
result with the saved state. Replay never dispatches a tool; a pending ticket stays
pending and accepts its original callback. Restoring requires the same
configuration, versions and limits.

Checkpoints contain evidence: store them where the host trusts them. Restoring
detects inconsistency, not a history rewritten consistently by an attacker, and
does not provide distributed ownership or exactly-once execution.

## Concurrency

A session serializes authorization and callbacks, including from several threads.
The verification service runs independent proofs on a bounded worker pool and
shares identical concurrent requests. A custom Dafny runner must be thread-safe or
installed with `VerificationService(max_workers=1)`, and must expose any mutable
settings through `cache_key()`.
