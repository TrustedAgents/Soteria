# Concepts and architecture

## What an application supplies

An application supplies four independent kinds of declaration. Each is a
`Protocol` implemented by an ordinary object with a `namespace`, a `version`, any
custom `types` it uses, and its definitions.

| Interface | Supplies |
| --- | --- |
| `ToolCatalog` | `ToolDefinition`s: typed parameters and result, a contract (`requires`, `ensures`), read and write resource groups, a description |
| `PlanLibrary` | `PlanDefinition`s: reusable plans, each with typed inputs, a result type and a contract |
| `PolicySet` | `Policy`s: a human-readable rule and the formal `Specification`s that enforce it |
| `TaskType` | a task category: its typed context, the policy sets it requires, the plans relevant to it |

Declarations contain no executable code. Tools are executed by the host, or by an
executor that binds tool IDs to functions (`CallableExecutor`).

`Soteria(tools=..., plans=..., policies=..., task_types=...)` loads these into an
immutable `ConfigurationSnapshot`. Loading validates every definition, type-checks
contracts and formulas, resolves references between components, and fingerprints
the content. It proves nothing: registration is not verification.

## The life of a session

```
engine = Soteria(...)                       configuration snapshot, verifier, executor
session = engine.start_session(task, ctx)   one task, one immutable context
artifact = session.verify(plan, inputs)     Dafny proof over the current history
session.install_plan(artifact, inputs)      admit the plan; tracking starts
loop:
  session.guidance(budget)                  what the plan allows next, within a token budget
  session.before_call(request)              contract and policy checks; a ticket or a refusal
  host executes ticket.request
  session.after_call(ticket, outcome)       record the event, check the result, advance the plan
session.before_finish()                     may the task be reported complete?
```

- **Verification** (`session.verify`) generates a Dafny program for the plan, the
  task's policies, the tool contracts and the concrete history so far, and runs
  Dafny. The result is an artifact bound to all of those premises. A plan is
  admitted on the verified path only with a complete proof.
- **Tracking** follows the actual calls against the installed plan. The tracker
  keeps every configuration of the plan that is consistent with what happened
  (the *frontier*). Nondeterministic choices stay open until an actual call
  distinguishes them.
- **Enforcement** checks every actual call, whether or not the plan was verified:
  argument and result types, tool contracts, and each policy at the phases it
  declares (before a call, after a call, at finish). A refused call never
  dispatches.
- **Guidance** renders the frontier as next actions with short references, so an
  agent can pick an action by ID without restating its arguments. It is advice;
  the selected action is still authorized normally.
- **Completion** (`before_finish`) is allowed only when some tracked path reached
  an accepting state, every finish-phase policy holds, and nothing is outstanding:
  no pending call, no breach, no uncertain write.

A static proof is conditional on the modeled path. After a deviation, a failed or
uncertain call, a contract breach or a tracking error, `session.proof_applicable`
becomes false; runtime enforcement continues regardless.

## Package map

```
interfaces/    the application-facing declarations and configuration loading
language/      the plan language: types, values, expressions, plans, parser,
               validation, compilation of sub-plans into one scoped graph
verification/  VerificationService, reports, sub-plan certificates, reachability
  dafny/       Dafny generation (expressions, traces, plans) and the runner
runtime/       Session, events, checks, decisions, evidence, provenance,
               historical reconciliation, checkpoints and replay
guidance/      PlanMachine and FrontierTracker, next-action options, rendering
               within a token budget, retrieval, residual and remaining views
planning/      catalogs of plan interfaces for planners; plan patches
adapters/      executors that bind declarations to callables
agent/         optional reference agent and its decision protocol
```

`engine.py` composes the configuration snapshot, the verification service and an
optional executor. `runtime/session.py` ties tracking, checks and verification
together for one task. `agent` drives a session from outside, as any host would.

## Public entry points

- `soteria` (for hosts): `Soteria`, `Session`, the interface types
  (`ToolDefinition`, `ToolContract`, `Effects`, `Policy`, `Specification`,
  `CheckPhase`, `TaskType`, `PlanDefinition`, ...), events (`CallRequest`,
  `ToolOutcome`, `OutcomeStatus`, `Alignment`), evidence types and
  `SessionCheckpoint`.
- `soteria.authoring` (for application authors): `parse_plan`,
  `parse_expression`, expression and plan IR constructors, `DecisionSpec`,
  `effect_schema`.
- `soteria.agent`: `Agent`, `AgentResult`, `StopReason`; the protocol types are
  in `soteria.agent.protocol`.
- `soteria.settings`: API key lookup for hosts that build model clients.
- `soteria.telemetry`: usage records and `summarize`.

Everything else is internal and may change.
