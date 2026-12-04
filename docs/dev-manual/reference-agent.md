# The reference agent

`soteria.agent.Agent` is an optional, bounded agent loop built only on the public
session interfaces. A host can use it as is, or read it as an example of how to
drive a session. It contains no model SDK: a `DecisionProvider` supplied by the
host turns each observation into a decision.

```python
from soteria.agent import Agent, StopReason
from soteria.agent.protocol import AgentLimits

agent = Agent(engine, provider, limits=AgentLimits(model_tokens=50_000))
result = agent.run(session)
if result.reason is StopReason.COMPLETE: ...
```

`Agent(engine, provider, *, limits, allow_unverified_plans=False, execute=None)`.
`execute` defaults to `engine.execute`; supply your own function to dispatch
through the host. `allow_unverified_plans` is the host's explicit permission to
admit a plan whose proof failed.

## The decision protocol

On each turn the provider receives an `AgentObservation` (task type, rendered
guidance, feedback from the previous decision, remaining token allowance) and
returns a `DecisionResponse(decision, usage)`. Decisions are in
`soteria.agent.protocol`:

| Decision | Effect |
| --- | --- |
| `SelectAction(action_id)` | take a guided action by its ID |
| `SubmitDecision(action_id, result)` | submit a typed value for a decision action |
| `ProposeCall(tool, arguments, alignment)` | propose a call that guidance did not offer |
| `Retrieve(reference, path, offset, limit)` | expand a reference within the retrieval budget |
| `RankEvidence(sources, offset, limit, descending)` | rank list items from recorded results by a numeric field |
| `SelectPlan(plan_id, bindings)` | install a registered plan |
| `Replan(plan, bindings)` | install a new plan |
| `RepairPlan(PlanPatch(base_fingerprint, states))` | replace named states of the current candidate |
| `Finish()` | ask to complete |

Every call still goes through `before_call`. Every plan, registered or new, is
verified against the current task, inputs, history and policies before it is
installed; a registered plan with a certificate is admitted from the certificate
plus a concrete check of its precondition. Natural-language claims are never
evidence, and a premature `Finish` becomes feedback, not success.

### Plan repair

A `PlanPatch` names the fingerprint of the exact candidate it edits and replaces
only the listed states, keeping other states, variables, signatures and contracts.
A stale fingerprint, a duplicate or an unknown state is rejected. Use `Replan` for
new variables, states or interfaces. A patched plan is fully validated and
verified again.

Verification feedback gives the candidate fingerprint, a reference to the full
report, and up to four attributed failures (obligation, phase, policy rule, plan
source line or historical call) and four unsupported obligations, with totals.
The raw verifier output stays behind the reference unless nothing could be
attributed, such as a timeout.

The failures come from `soteria.verification.reports.failure_diagnostics(report,
policies, tools=, plans=, history=)`, which any host can use. Given the plans, a
failed tool precondition is also restated over the call's own argument
expressions (`at_call`). Given the session history, a policy failure located at a
call whose constant arguments repeat a successful recorded call names that event
(`repeats_event`): the proof does not assume a repeated call returns what it
returned before, so the repair is to use the recorded result.

### Ranking evidence

`RankEvidence` compares options without the model doing arithmetic over raw
results:

```json
{"rank":{"sources":[{"event":2,"path":["offers"],"by":["amount"]},
                    {"event":3,"path":["offers"],"by":["charges","*","amount"]}],"limit":3}}
```

Each source selects a list in a successful result and a numeric field per item;
`*` sums across members. The host ranks the complete lists before paging; ties
keep source order. Each row points to its original event and item path. Ranking
reads history only; it neither refreshes evidence nor authorizes anything.

## Stopping

`AgentResult(reason, completion, metrics, message)`. `StopReason` is:

- `COMPLETE`: `before_finish` allowed completion;
- `HALTED`: the plan refused to proceed and nothing else is outstanding; not a
  completed task;
- `BLOCKED`: a pending callback, a breach or an uncertain write returns control to
  the host;
- `LIMIT`: an effort limit was reached;
- `USAGE_UNAVAILABLE`: a token limit is active and the provider reported no usage;
- `ERROR`.

Completion is checked deterministically before each model call, so a finished
task costs no extra request.

## Limits

`AgentLimits` bounds `turns`, `replans`, `retrievals`, `blocked_calls`,
`blocked_decisions` and `model_tokens`, and sets the token budgets for guidance,
retrieval and feedback. Usage counts even for decisions that a limit rejects. The
provider must cap each request at the remaining allowance it is given; input
tokens are known only afterwards, so the limit is checked after every response.

## Token accounting

`soteria.telemetry` records usage per model call (`TokenUsage`, `ModelCallUsage`,
by kind: planning, execution, repair) and per attempt (`AttemptMetrics`).
`summarize(attempts)` reports tokens per completed conformant task across all
attempts, failures included. Missing usage stays missing: the ratio is unavailable
when usage is incomplete, when estimated and reported counts are mixed, or when
nothing completed conformantly.

## Prompting helpers

`soteria.agent.prompting` reads a model's reply as one JSON object (`reply_json`;
also inside one code fence or after a sentence, never with text after it) and
shows a write's receipt compactly (`write_receipt`). `soteria.agent.evidence`
ranks recorded results (`RankEvidence`) and lists the records that results name
and no successful call has read (`unread_records` over `Session.history`, from the
application's `RecordReference` declarations).

Working-method texts, message checks and evidence views shaped by one workload
belong to that workload's agent, not to the package: the τ² agent keeps its own in
`benchmarks/tau2_airline/prompting.py`.
`benchmarks/model_provider.py` is an example `DecisionProvider` for the OpenAI
Responses API; the τ² agent in `benchmarks/tau2_airline/agent.py` is a fuller one.
