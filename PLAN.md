# Soteria implementation plan

Build an embeddable library that verifies hierarchical plans with Dafny, guides an existing agent through the remaining plan, and checks the agent's actual tool calls against contracts and policies. Provide a small reference agent using the same public interfaces. Worklist correctness and total token consumption are release criteria.

The first version uses Dafny as its sole static verification backend and supports plan-guided execution. The host retains its reasoning loop and tool selection. Users supply tool catalogs, plan libraries, and policy sets through independent public interfaces, with implementations in their own application or separately installed packages. Task types identify categories of work and select their applicable policies and relevant sub-plans. Soteria supplies guidance, mediates tool calls, and checks completion. The paper defines the intended framework; prototype defects become regression cases rather than compatibility requirements.

**Initial implementation defaults.** Use Python, an immutable typed intermediate representation, restricted Python plan syntax extended with explicit nondeterministic choice, acyclic hierarchical control flow, and finite collection iteration. Preserve ordinary `if/elif/else` ordering. Serialize tool dispatch within each session initially. Support asynchronous external tool results through an explicit pending-call lifecycle. Keep framework and model-provider dependencies in adapters. These defaults can be revised during design review.

The runtime guarantee applies to supported specifications over observed actions, arguments, results, and recorded derivations, with all relevant calls passing through the adapter. Tool contracts remain assumptions for static verification. Result checks detect a contract breach after execution; they cannot undo an external effect. Completion checks identify outstanding obligations without promising that recovery will always succeed.

**Architecture.** Keep the responsibilities below separate. The package names are an initial layout, not a requirement to create a large abstraction hierarchy.

| Component | Responsibility |
| --- | --- |
| `interfaces/` | Public `ToolCatalog`, `PlanLibrary`, `PolicySet`, and `ToolExecutor` protocols, immutable definitions including `TaskType`, and loading diagnostics. Users implement the extension interfaces outside Soteria. |
| `language/` | Plan and policy syntax trees, types, source locations, validation, and normalization. |
| `verification/dafny/` | Dafny translation, obligation manifest, subprocess execution, diagnostics, and verification reports. |
| `runtime/` | Sessions, typed values, event history, provenance, policy monitoring, and the tool-call lifecycle. |
| `guidance/` | Tracking all possible execution configurations, residual plan construction, and bounded prompt rendering. |
| `planning/` | Optional plan generation, focused repair, selection of reusable sub-plans, and cache validation. |
| `adapters/` | Tool wrappers and host hooks for existing agents, including external execution. |
| `agent/` | A minimal agent that plans, consumes guidance, proposes actions, and requests completion. |
| `telemetry/` | Token usage, call counts, verification coverage, runtime outcomes, and evaluation reports. |

The semantic core must import neither agent implementations nor model SDKs. A session owns execution state; a plan owns immutable structure; a verification report owns proof results. Dafny representations remain inside the verification backend.

**Independent extension interfaces.** Soteria owns the interfaces, supported specification language, and validation machinery. Users own their application definitions and can publish each component independently. Airline and filesystem examples live under `examples/airline/` and `examples/filesystem/` or in separate packages and consume only the public API.

| Interface | Contents | Typical reuse boundary |
| --- | --- | --- |
| `ToolCatalog` | `ToolDefinition` objects with schemas, `ToolContract` objects, and effect metadata. | A service or application; shared across task categories. |
| `PlanLibrary` | `PlanDefinition` objects with parameters, `PlanContract` objects, applicability metadata, and reusable sub-plan bodies. | An application or task family; may reference tools from several catalogs. |
| `PolicySet` | `Policy` objects linking human-readable rules to formal `Specification` objects and their applicability. | Application-wide requirements or rules for a category of tasks; independent of the chosen plan. |

Use small structural Python protocols so users can supply these components without inheriting from framework base classes. The proposed interfaces are:

```python
from typing import Protocol


class ToolCatalog(Protocol):
    namespace: str
    version: str
    types: tuple[TypeDefinition, ...]
    tools: tuple[ToolDefinition, ...]


class PlanLibrary(Protocol):
    namespace: str
    version: str
    types: tuple[TypeDefinition, ...]
    plans: tuple[PlanDefinition, ...]


class PolicySet(Protocol):
    namespace: str
    version: str
    types: tuple[TypeDefinition, ...]
    policies: tuple[Policy, ...]
```

The contained definitions are immutable public values built using Soteria's typed language. `ToolContract` describes a tool's preconditions and postconditions. `PlanContract` describes a sub-plan's required inputs and promised outcomes. Each `Policy` has a stable ID, human-readable rule, applicability, and one or more `Specification` objects with explicit formulas, checking phases, obligation scopes, and diagnostic text. Track coverage per specification; a rule without a formal specification cannot be claimed as verified or enforced. A plan contract does not replace an applicable policy.

Each component may declare application-specific records and enums assembled from supported types, or reference types declared by another component. Its `types` tuple can be empty. Builders keep authoring concise; declaration from Python code produces the same inspectable representation as serialized definitions. Reusing a shared type definition does not require bundling tools, plans, and policies together.

**Task categories and policy applicability.** `TaskType` is an immutable descriptor for a category such as reservation cancellation. It has a stable ID, description, version, references to required task-specific policy sets, and references to relevant plans. It selects reusable definitions without owning tool implementations or duplicating plan bodies. Policies declare whether they apply application-wide or to specified task types. Validate that task-type references include the sets required by that task-specific applicability; a missing reference must produce a configuration error rather than omit a rule. Application-wide policies apply independently of these references.

Application-wide policies always apply. For a selected task type, all applicable task policies are added cumulatively. Relevant plans guide selection; the planner can choose or generate a suitable plan without weakening those policies. The host supplies the task type when starting a session. Any model-suggested classification requires host validation before it can select enforcement requirements. The first version pins the task type for the session; sub-goal changes and plan replacement cannot drop its rules or outstanding obligations.

**Separate tool execution.** A host-supplied `ToolExecutor` maps canonical tool IDs to its local functions or services and executes the exact call authorized by the session. Hosts that already own execution use `before_call` and `after_call` instead. Declarative components contain no live clients, credentials, or mutable session state. An application package may export catalogs, libraries, policy sets, task types, and an executor, but they remain independently replaceable.

For example, a user package can compose these components through the proposed public API:

```python
from soteria import Soteria
from my_airline import (
    AirlineTools,
    AirlinePlans,
    AirlinePolicies,
    CancellationPolicies,
    CancellationTask,
    AirlineExecutor,
)

engine = Soteria(
    tools=[AirlineTools()],
    plans=[AirlinePlans()],
    policies=[AirlinePolicies(), CancellationPolicies(policy_config)],
    task_types=[CancellationTask()],
    executor=AirlineExecutor(airline_client),
)
session = engine.start_session(task_type="acme.airline.cancellation")
```

`AirlineTools`, `AirlinePlans`, and the two policy classes implement `ToolCatalog`, `PlanLibrary`, and `PolicySet`, respectively. `CancellationTask()` returns a `TaskType` referencing the cancellation policy set and relevant sub-plans. Airline policies apply application-wide; cancellation policies declare their task-type applicability. The constructor accepts collections so independently packaged components can be combined without an aggregate extension interface.

Registration follows these rules:

- Load catalogs, libraries, policy sets, and task types explicitly through their constructor arguments. Allow policy sets to constrain tools from independently supplied catalogs and plan libraries to reuse those tools. Resolve all dependencies before admitting a session.
- Namespace component, tool, plan, policy, specification, type, and task-type IDs, such as `acme.airline.cancel_reservation`. Reject conflicting definitions and unresolved references; identical shared definitions may be deduplicated by canonical content. Applicable policies from composed sets apply cumulatively; a component cannot silently replace another component's rules. Host-facing tool aliases map explicitly to canonical IDs.
- Validate schemas, expressions, references, effect declarations, and the available static and runtime checking capabilities. New tools and business policies using supported constructs require no Soteria changes. New expression primitives require defined verification and runtime semantics before they can participate in a guarantee.
- Normalize and deeply freeze the assembled definitions into a `ConfigurationSnapshot`, an internal immutable record of the composition, not another user extension interface. Compute its fingerprint from canonical content, language version, component versions, and task-type declarations. Keep proof status separate from declarations: registering a sub-plan does not certify it.
- Pin each session to its snapshot and resolved task requirements. Component mutation cannot change an active session's semantics. A changed definition creates a new snapshot and invalidates affected compilation and verification caches even if the author forgot to increment a version. Live migration of an existing session is outside the initial interface; plan replacement within its pinned configuration remains supported.
- Validate executor bindings against the declared tool IDs and schemas. A missing binding is a configuration error when Soteria owns dispatch; an external-execution host accepts that binding responsibility. Contracts remain assumptions about implementation behavior, checked at the runtime boundary where possible.
- Load descriptions once per snapshot and resolve applicability once per session. Render only relevant tool and plan interfaces and evidence into agent prompts while retaining all applicable specifications for enforcement. Independent extensions must not add per-step LLM calls or repeatedly inject every catalog, library, and policy set.

**Public integration contract.** Develop these operations together with the first working example:

| Operation | Required behavior |
| --- | --- |
| `Soteria(tools, plans, policies, task_types, executor=None)` | Load independent catalogs, libraries, policy sets, and task-type descriptors, validate their composition, and freeze the configuration with optional host-supplied execution. |
| `engine.start_session(task_type, context=None)` | Resolve and pin the task type, applicable specifications, and configuration before admitting calls. The initial context defaults to empty. |
| `session.verify(plan, bindings=None)` | Return the compiled artifact and explicit results for every requested obligation, bound to the configuration fingerprint, task type, resolved specifications, and pinned session context. Record concrete plan bindings and actual history as proof premises for validation when installing the artifact. |
| `session.install_plan(artifact, bindings)` | Validate dependencies and assumptions, install new guidance, and preserve execution history and outstanding obligations. |
| `session.guidance(budget, cursor)` | Return structured current guidance, including alternative next actions, unresolved evidence, and tracking coverage, with a compact snapshot or versioned update for the host. |
| `session.before_call(request)` | Normalize and freeze arguments, check preconditions and applicable policies, and return a rejection or a ticket bound to the pending call, frontier revision, candidate transitions, and alignment intent. |
| `session.after_call(ticket, outcome)` | Record the actual outcome once, perform result checks, update obligations and all matching frontier alternatives atomically, and return actionable feedback. |
| `session.record_decision(binding)` | Validate explicit computed or `llm_eval` bindings and their postconditions before using them to resolve plan state. |
| `session.before_finish()` | Report plan acceptance separately from policy conformance, require a fully evidenced accepting witness for plan completion, and expose unresolved checks, incomplete tracking, or outstanding obligations. |

A convenience tool executor performs the before-call, dispatch, and after-call sequence. Hosts that execute tools externally use the paired hooks and must handle their decisions. The reference agent uses this same contract. Agent reasoning text is not evidence that a computation or tool call succeeded.

**Worklist semantics and nondeterministic frontiers.** Maintain a frontier containing every execution configuration consistent with the observations and the alignment rules below. Derive the displayed worklist from this frontier. Several enabled transitions may be valid alternatives; tracking ambiguity alone does not require replanning. The update algorithm remains deterministic: the same frontier and recorded event produce the same successor set.

A configuration contains the plan revision, control location, scoped variable bindings, sub-plan invocation stack, iteration positions, unresolved event alignments, and references to the evidence and path-specific checks needed for further execution. Give each invocation, transition instance, iteration occurrence, and actual tool call a stable identity. Repeated collection values still have distinct occurrences. All configurations refer to one authoritative event history; alternative interpretations never create additional tool executions or duplicate policy events.

An explicit nondeterministic choice enables every alternative whose guard is known to be true. Ordinary `if/elif/else` keeps its ordered meaning. Store this distinction in the typed representation and preserve it in the interpreter and Dafny translation. Unknown guards remain unresolved and cannot authorize progress or establish completion. Alternative configurations describe possible paths; parallel branches that must all finish would require a separate construct with explicit join semantics and are outside the initial design.

For example, when both contact routes are enabled:

```mermaid
flowchart LR
    S[Start] -->|"lookup(user)"| E[Email route]
    S -->|"lookup(user)"| M[SMS route]
    E -->|"send_email(...)"| F[Accept]
    M -->|"send_sms(...)"| F
```

One successful lookup produces both route configurations with their own result bindings. A subsequent matching email call advances the email route; under the default alignment rule, the SMS alternative is discarded. The lookup was executed once, and completing the email route does not require an SMS call.

**Frontier updates and alignment.** Apply the following rules to tool outcomes and, where applicable, validated decision events:

1. Compute the closure of enabled pure routing and variable updates, retaining all nondeterministic alternatives until they reach an observable step, an unresolved guard, or a terminal state. These internal steps consume no tool event. Acyclic control flow and finite iteration keep this closure finite.
2. Before dispatch, match eligible transitions using the tool, canonical typed arguments, invocation context, and known guard values. Track alternatives whose eligibility cannot yet be determined separately as unresolved. Bind both sets and their pre-call configurations to the ticket. Neither an unresolved match nor a pending call completes a transition. An optional step hint helps identify candidates but cannot bypass eligibility or choose the first match implicitly.
3. When the outcome arrives, record it once and perform the common contract and policy checks. Compute every matching successor from the same pre-event configurations, applying the actual result bindings and the transition's required checks. A single event may advance several alternative paths, but cannot satisfy two successive observable steps within one path. Duplicate callbacks have no further effect. Blocked, failed, uncertain, and pending calls cannot fabricate successful progress; a modeled failure outcome is handled explicitly.
4. In the default `auto` alignment mode, a matching action counts as plan progress: retain all matching successors and discard alternatives established to be incompatible. Retain unresolved alignments without granting them successful progress; later reconciliation must establish eligibility at the original call time. Do not also retain an unchanged copy of every configuration by arbitrarily treating that action as a deviation. The host can explicitly mark an intended deviation with `alignment="off_plan"` before dispatch; record that intent in the ticket and history. An off-plan call does not complete a planned step, even if its tool and arguments match one.
5. If no transition matches and no alignment remains unresolved, retain the call as a deviation and reassess the existing frontier using its actual effects. Preserve control positions where valid and invalidate stale observations. Surface unresolved alignment or request replanning when evidence is insufficient. A contract breach or failed result check remains a failure; it cannot be relabeled as a harmless deviation to hide the violation. Missing evidence remains unresolved rather than proving a branch incompatible.
6. Apply pure-transition closure to the successors and merge only equivalent configurations. Equivalence must preserve future behavior, scoped bindings, invocation and iteration identity, provenance, and outstanding path-specific checks. Reaching the same graph node is insufficient. Keep shared continuations and distinguish accepted from halted sub-plan outcomes and their return bindings.

The frontier is exhaustive relative to this explicit alignment convention. Supporting every possible alignment that may ignore arbitrary matching calls would require retaining additional unchanged alternatives and is outside the initial design. All actual calls, including explicit deviations, still undergo the same runtime enforcement. Policies and obligations derived from actual history cannot disappear when an alternative is pruned, and prerequisites from different configurations cannot be combined to authorize an action.

Reuse prior observations only under defined argument, provenance, and freshness rules. Tool effect metadata and resource versions determine invalidation where available; a matching tool name or equal value alone does not establish freshness or provenance. Keep actual past completion separate from whether an observation remains suitable for a future decision. Replanning preserves the former and reassesses the latter.

**Acceptance and frontier limits.** One fully evidenced accepting configuration establishes plan acceptance under alternative-path semantics. Other alternatives need not finish. Retain an auditable witness identifying its path, event bindings, outputs, and satisfied postconditions; uncertainty about a required fact cannot supply that witness. If accepting alternatives imply different outputs, the selected output must be supported by the chosen witness. Plan acceptance, policy conformance, safe refusal, and task utility remain separate outcomes. Completion checks independently evaluate every applicable specification and outstanding obligation over the actual history.

Use shared immutable structures, indexed matching, and deduplication of equivalent configurations to control frontier growth. Render a compact set of alternative next actions with their arguments and conditions instead of enumerating every path; retain the full frontier internally. No additional LLM calls are needed for tracking or rendering. If a resource limit prevents complete tracking, report incomplete coverage and require recovery before claiming authoritative plan completion. Never silently discard alternatives or weaken runtime enforcement to meet a token or memory budget.

Implement in the following order. Each phase has an exit condition that makes the next phase reviewable.

1. **Specify the supported semantics and regression cases.**

   Define the type system, expression evaluation, ordered branching and explicit nondeterministic choice, tool outcomes, plan invocation, collection snapshots, and explicit decision bindings. Specify configuration identity, pure-transition closure, event consumption, alignment intent, configuration equivalence, and accepting witnesses. Distinguish unknown evidence from a choice between known enabled transitions. Define the initial policy fragment and how each construct is checked statically, before a call, after a result, or at completion. Mixed safety and future obligations must have compositional semantics; unsupported forms must be diagnosed explicitly.

   Separate proof statuses (`proved`, `disproved`, `unknown`, `unsupported`, `error`) from runtime statuses (`satisfied`, `violated`, `pending`, `uncheckable`, `error`). Use `disproved` only when a validated counterexample establishes a violation; an unsuccessful Dafny proof attempt alone is not a disproof. A pending result-dependent obligation may be deferred to its declared phase. An uncheckable pre-execution safety requirement cannot become an approval.

   Create small cancellation, file-write, and alternative-contact examples, plus an independent reference interpreter that enumerates finite execution paths under the declared alignment rules. Turn the prototype findings below into expected-behavior fixtures. Specify the session scope of policies so changing sub-goals or pruning alternatives cannot reset obligations accidentally. Define exact versus incomplete tracking coverage independently of proof and policy statuses.

   **Exit condition:** each supported construct has defined static and runtime behavior; examples specify expected guidance and outcomes after every event.

2. **Build the typed language and independent extension interfaces.**

   Implement immutable plan, expression, contract, policy, and tool definitions with source locations and stable identities. Parse restricted Python directly into this representation and add an explicit construct for nondeterministic choice without changing ordinary conditional semantics. Validate types, variable availability, call signatures, terminal states, and sub-plan dependencies before verification or execution. Support routing, assignments, tool calls, decisions, invocations, and finite iteration. Preserve choice semantics through serialization and include the language version in artifact compatibility checks.

   Implement `ToolCatalog`, `PlanLibrary`, `PolicySet`, `TaskType`, the immutable definition types, public authoring builders, and component loading. Resolve namespaces and dependencies, validate composition and checking capabilities, and produce a fingerprinted `ConfigurationSnapshot`. Resolve application-wide and task-specific policies separately from plan selection. Bind tool execution separately. Give components, task types, and sub-plans version identifiers. Registration alone must not mark a sub-plan as verified. Preserve concrete runtime values independently of backend encodings.

   Build the airline and filesystem examples as user-owned packages using only the public API. Compose an independently packaged policy set with a tool catalog and plan library. Reuse one catalog across multiple task types with different applicable policies. Check duplicate IDs, unresolved dependencies, executor-binding mismatches, unsupported expressions, component mutation, and changed definitions with unchanged version labels. Validate policy applicability and reject task-type definitions that omit required sets.

   **Exit condition:** external fixture packages independently supply tools, plans, and policies without modifying or importing Soteria internals; task types compose them with the expected requirements; the example plans compile with precise diagnostics; invalid definitions and plans are rejected; canonical artifacts can be serialized and restored without solver or agent objects.

3. **Implement Dafny verification with complete coverage reporting.**

   Translate typed plans and contracts into Dafny. Generate an obligation manifest before invoking the verifier, mapping each obligation to its originating contract or policy and specification IDs, plan location, scope, and source span. Record backend version, assumptions, configuration snapshot fingerprint, task type, resolved specifications, and any analysis bounds in the report.

   Check tool preconditions, exhaustive guards under reachable-state conditions, successful return postconditions, and supported policy obligations. For explicit nondeterministic choices, allow overlapping true guards and verify every enabled alternative and its continuations. Encode these choices with guarded alternatives or equivalent obligations; never introduce first-match priority. The existence of a safe path cannot establish safety of all permitted choices. Preserve ordered conditionals separately.

   Require every reachable nonterminal valuation to enable at least one transition; finding one satisfiable guard valuation is insufficient for this nonblocking property. Distinguish deadlock freedom from termination and external tool termination assumptions. Check safety at relevant prefixes, including paths that later halt; check completion obligations at their defined boundary. Static checking of all choices and runtime acceptance by an evidenced path serve different purposes.

   Represent absent calls with empty logs so a missing existential witness causes the appropriate failure. Never omit a policy because a required action is absent. Translation gaps, timeouts, startup failures, and unattributed errors remain explicit; none may be reported as a proof.

   Verify sub-plans before reusing their contracts. Report which properties compose through those contracts. Cross-boundary trace properties require a supported composition rule or remain explicitly unproved statically and monitored over the session history. For finite iteration, either prove the generated loop obligations or report the actual bound used. Runtime admission must enforce any bounds and assumptions on which a relied-upon proof depends.

   **Exit condition:** positive examples, including overlapping safe choices, verify with the selected Dafny version; an unsafe enabled alternative prevents a full safety proof even when another alternative is safe; every requested obligation appears in the report with an accurate status.

4. **Build the session and common enforcement lifecycle.**

   Implement typed call requests, pending tickets, outcomes, append-only history, and explicit value references. Store immutable snapshots of arguments and results so later host mutations cannot rewrite evidence. Tickets bind the exact checked arguments, tool definition, session and frontier revisions, candidate transitions, and `auto` or `off_plan` alignment intent. Pin the pre-call configurations so result handling does not reevaluate eligibility using later evidence. Serialize dispatch per session, correlate external results, and process duplicate deliveries idempotently. A timeout with uncertain effects must not be treated as proof that nothing happened or automatically retried as a fresh write.

   Evaluate the supported policy representation against concrete values and authoritative history. Maintain pending result checks and future obligations explicitly. Record each actual call once, regardless of how many frontier configurations it advances, including calls whose results violate a contract. Pruning an interpretation cannot remove an actual policy event or obligation. Propagate an integrity failure through sub-plan boundaries rather than converting it to an ordinary halted outcome.

   Track provenance by specific call results, fields, and validated transformations. Literal equality can support a relational check, but cannot certify derivation. Opaque LLM computations carry only the guarantees established by validated outputs and explicit assumptions. Integrations lacking required provenance receive an explicit unsupported or uncheckable result.

   Add versioned session snapshots and replay for the supported in-process lifecycle. Preserve the full frontier, tracking coverage, alignment decisions, accepting witnesses, pending calls, and obligations across resumptions. Plan replacement preserves actual history and obligations while establishing a new frontier from validated bindings and evidence. Require the matching configuration, task type, and resolved specifications when restoring a session or installing a verified artifact. Partial proof reports may supply guidance only under an explicit admission policy for structural validity, required guarantees, and runtime coverage.

   **Exit condition:** local and external execution produce equivalent semantic histories; all execution paths apply the same checks; result violations and unresolved completion obligations remain observable.

5. **Implement precise plan tracking and the worklist.**

   Implement the worklist semantics above as a deterministic update of a set of possible execution configurations. Index eligible transitions for matching, retain routing and binding information, instantiate sub-plans with scoped values, and track collection progress per occurrence. Compute all successors from the same pre-event frontier, then apply pure-transition closure and merge equivalent configurations. Preserve legitimate alternatives instead of choosing the first tool-name match. Implement the declared alignment convention and explicit deviations consistently.

   Connect tracking to the common runtime event stream so ordinary execution, recovery, external callbacks, and replanning cannot update progress differently. Build a residual plan view containing alternative current steps, unresolved guards, future structure, and outstanding obligations. Derive plan acceptance from an evidenced accepting configuration and check actual-history obligations independently. Never require all mutually alternative paths to finish or combine partial progress from incompatible paths.

   Validate incremental tracking against the independent path-enumerating interpreter using generated small plans and traces. Compare complete configuration sets and accepting witnesses after each event. Check that snapshot restoration and replay produce the same frontier, that reordering explicit alternatives does not change results, and that additional irrelevant actions cannot incorrectly complete planned work. Exercise resource limits and require explicit incomplete coverage without silent pruning.

   **Exit condition:** every worklist regression passes, including overlapping choices, nested and repeated calls, alternative acceptance, and explicit deviations; branch pruning preserves valid continuations and actual obligations; duplicate events and plan replacement cannot invent progress; resource limits cannot produce false claims of complete tracking.

6. **Add bounded guidance and efficient planning.**

   Render a compact current snapshot with alternative actionable steps, required evidence, unresolved conditions, outstanding obligations, tracking coverage, and a short view of the remaining goal. Group equivalent next actions while preserving their arguments, enabling conditions, and links to supporting configurations. Show that alternatives are choices rather than a checklist of tasks that must all finish. Expand sub-plans as execution reaches them. Share common structure internally and compute these views without LLM calls.

   Select context by dependencies of current guards, arguments, decisions, and obligations. Retain complete results internally; render needed fields and stable references with an explicit retrieval path. Semantic checks always consume complete typed values. Use a configurable token budget, with a tokenizer supplied by the adapter or a documented estimate. If required information cannot fit, request expansion explicitly instead of truncating it silently.

   Supply snapshot versions and delta cursors, with compact resynchronization after missed updates. The reference adapter replaces stale guidance and avoids duplicating native tool schemas, prior worklists, and full result payloads. Existing-agent adapters document which prompt changes the host must support to obtain these savings.

   Reuse parameterized sub-plans from `PlanLibrary` with valid assumptions. Cache compiled artifacts and verification reports by plan content, configuration snapshot fingerprint, task type, resolved specifications, and all other relevant dependency versions; include concrete evidence when a proof depends on it. Avoid task-name-only cache keys. Repair the affected plan fragment with focused diagnostics, then revalidate and reverify every affected obligation. Send the planner relevant sub-plan interfaces by default and expand implementation detail when needed. Selecting fewer plans or rendering fewer policy descriptions must not reduce the enforced specifications.

   **Exit condition:** guidance respects its budget or returns an explicit expansion requirement; long traces and large frontiers do not require enumerating every path in prompts; rendering and tracking use no extra LLM calls; full internal evidence and alternatives remain available within declared resource limits; exceeded limits produce explicit incomplete tracking.

7. **Deliver integrations, the reference agent, and evaluation.**

   Provide a local tool wrapper, an external-execution example, and a minimal reference agent with a pluggable model interface. The agent accepts independently supplied tool catalogs, plan libraries, policy sets, and a host-selected task type. It generates or selects a plan, repairs within a budget, consumes guidance, proposes calls or explicit decisions, and requests completion. It uses public APIs throughout. Publish an extension-authoring guide and standalone example packages showing custom types, tool and plan contracts, policies linked to formal specifications, task categories, and separate executor bindings.

   First run reproducible end-to-end scenarios for cancellation, file-write verification, nondeterministic contact routes, multiple invocations, recovery, and cross-turn replanning. Include traces that retain several alternatives before a later call distinguishes them. Then evaluate a fixed representative subset of the existing benchmarks using the same tasks, models, policies, and execution budgets across compared configurations. Keep benchmark setup outside the library.

   Compare compact guidance with a full-context renderer using the same corrected runtime. Use the prototype only as a separately labeled historical baseline, because its tracking and conformance bugs can distort efficiency comparisons. Replay fixed traces to isolate rendering overhead, and run complete tasks to measure the effect on agent behavior.

   **Exit condition:** both host integration paths and the reference agent complete examples using externally supplied catalogs, libraries, and policy sets; conformance is independently evaluated; token and task outcomes are reported together; remaining unsupported constructs are documented.

**Required regression coverage.** Every identified prototype defect must have a reproducer and a corrected expectation before its replacement component is considered complete.

| Scenario | Required outcome |
| --- | --- |
| Same tool called for different reservations | Only eligible instances with matching arguments advance; calls for another reservation cannot complete them. |
| Same tool and arguments appear in multiple steps | All matching alternative configurations advance; within each path, control context and invocation identity prevent skipping successive calls. |
| Several guards are true in an explicit choice | Every matching successor is retained; reordering alternatives does not change the frontier. |
| Several conditions are true in an ordinary `if/elif` | The declared priority is preserved in tracking and verification. |
| One call matches two alternative transitions | It executes and enters history once; both valid successors retain their own bindings. |
| Two consecutive steps require identical calls | One event completes at most one observable step in each execution path. |
| Paths reach the same node with different bindings, provenance, or obligations | Configurations remain separate unless equivalence is established; evidence cannot be mixed across alternatives. |
| Pure routing branches before or after an observed call | All enabled internal alternatives are explored without consuming the call again. |
| One alternative accepts while another still has steps | A fully evidenced accepting witness establishes plan acceptance; actual-history policy obligations are still checked. |
| A branch is pruned after an action created a policy obligation | The obligation survives and cannot be bypassed by choosing another interpretation. |
| An enabled alternative is unsafe while another is safe | Dafny cannot report the entire choice as proved safe. |
| A guard is false or cannot yet be evaluated | Its transition does not advance; unresolved evidence remains visible. |
| One alternative matches while another has an unknown guard | Known matches advance; unresolved alignment is retained without claiming success and can be resolved only with evidence valid at the original call time. |
| Routing branches lead to a shared continuation | Only unreachable alternatives disappear; the continuation remains. |
| A nested sub-plan is invoked twice | Local values and progress stay isolated; return outcomes bind to the correct caller. |
| A collection contains duplicate values or a failed iteration | Occurrences remain distinct; completed iterations do not complete the entire collection. |
| A result is delayed, duplicated, or delivered to the wrong ticket | Correlation prevents duplicate or incorrect advancement. |
| A call is blocked, fails, or has uncertain effects | Successful plan progress is not fabricated; the actual outcome is retained. |
| An off-plan call succeeds | It enters history and affects relevant facts without completing an unrelated step. |
| An `auto` call matches only some alternatives | Retain all valid matching successors and discard incompatible alternatives under the declared alignment convention. |
| A call explicitly marked `off_plan` also matches an enabled step | Its effects and policies are checked, but it does not advance that step; the recorded intent survives replay. |
| No transition matches, or a result violates a contract | An unmatched call triggers deviation handling; a violation stays visible and cannot be hidden by relabeling it. |
| A write invalidates an observation used by later guidance | Freshness rules require renewed evidence or replanning. |
| A sub-goal changes or a new plan is installed | Past effects and outstanding obligations remain in the session. |
| A decision has an invalid output or unmet postcondition | Its bindings cannot select a branch or satisfy downstream requirements. |
| A policy needs a missing call or an unsupported translation | Missing witnesses fail; unsupported obligations are reported explicitly. |
| A tentative check depends on an unavailable result | The obligation is deferred and actually rechecked after the result. |
| A contract fails inside a sub-plan | The integrity failure propagates and cannot become ordinary successful recovery. |
| The agent requests completion with outstanding obligations | Completion eligibility is denied and requirements are surfaced. |
| Context exceeds the guidance budget | Essential facts remain accessible through explicit references and expansion. |
| Many configurations share the same next action | Guidance groups equivalent actions with their conditions while preserving the full internal alternatives. |
| A frontier resource limit is reached | Tracking coverage becomes explicitly incomplete; no alternatives are silently dropped and authoritative plan completion requires recovery. |
| A multi-configuration session is snapshotted and replayed | The same frontier, alignment decisions, accepting witnesses, pending calls, and obligations are restored. |
| Two components define conflicting IDs or unresolved references | Loading fails with diagnostics identifying the contributing components. |
| An independent policy set constrains tools from a separate catalog | Its applicable specifications participate in verification, runtime enforcement, and completion checks. |
| Two task types reuse the same tools with different rules | Each session enforces its task-specific policies together with all application-wide policies. |
| A task type omits a policy set required by declared applicability | Configuration validation rejects the omission rather than weakening enforcement. |
| A different plan is selected or a policy description is omitted from guidance | All applicable specifications and existing obligations remain enforced. |
| A policy has no formal specification or one of its specifications is unsupported | Coverage remains explicit; the policy cannot be reported as fully verified or enforced. |
| A definition changes without its declared version changing | Its content fingerprint changes and affected cached artifacts cannot be reused. |
| A component mutates after a session starts | The session's frozen definitions and existing evidence retain their original meaning. |
| An artifact or restored session has a different configuration fingerprint, task type, or applicable specifications | Compatibility validation rejects reuse rather than applying stale proofs or semantics. |

**Efficiency and release evidence.** Record input and output tokens, cached input separately where available, planner and executor calls, repair attempts, guidance size, retrieval overhead, verification time, tool-call count, blocks, and actual violations. Also record peak frontier size, configuration deduplication, tracking time and memory, distinct rendered actions, and incomplete-coverage events. Measure whether grouping alternatives bounds prompt overhead without losing tracking precision. The main efficiency comparison is aggregate tokens consumed across all attempted tasks divided by successfully completed conformant tasks, accompanied by success rate and the token distribution. This includes tokens spent on failed attempts and avoids rewarding early abandonment.

The release requires complete obligation accounting, the regression suite, reference-interpreter comparisons, external extension conformance and composition tests, local/external adapter parity, session replay checks, and an end-to-end report showing the effect of compact guidance on both tokens and task outcomes. Set numerical budgets from the initial measurements; do not claim an arbitrary reduction before measuring it. Correctness checks remain mandatory when tuning budgets.

**Source anchors.** The design follows the [paper's design sections](../anchor/paper/-NeurIPS-26-Plan-Verification/3.design/0.design_main.tex) and [formalization appendix](../anchor/paper/-NeurIPS-26-Plan-Verification/7.appendix/A/A.formalization.tex). Regression starting points include [worklist construction and rendering](../anchor/src/soteria/api/pvsg.py), [conversational execution](../anchor/src/soteria/api/conversational.py), [runtime specification checks](../anchor/src/soteria/verify/spec_guard.py), [trace evaluation](../anchor/src/soteria/verify/trace.py), [Dafny specification emission](../anchor/src/soteria/verify/dafny/spec_emitter.py), [verification reporting](../anchor/src/soteria/verify/verifier.py), and [existing worklist tests](../anchor/tests/test_worklist.py).
