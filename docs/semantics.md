# Executable semantic fragment

The initial value types are exact integers, booleans, strings, unit (`None`),
finite sequences, and records with exactly their declared fields. Tool inputs
and outputs are copied into deeply immutable values. Matching uses typed equality:
`true` and integer `1` are different values, including inside collections.

Expressions are literal values, declared variables, record field access, and
closed operations: boolean `not/and/or`, typed equality/inequality, integer
comparison and arithmetic (`+`, `-`, `*`), sequence length, and sequence indexing.
Negative and out-of-range indices are errors. Collection literals declare their
types explicitly. Unknown constructs and mixed operand types are errors.

Expression evaluation returns a value, a set of missing variable names, or an
error. Missing evidence is distinct from a unit value. Boolean operations use
three-valued logic: `false AND unknown` is false; `true OR unknown` is true;
other unresolved combinations remain unknown. All operands are checked and
evaluated, so a malformed operand or bounds error is never hidden by a boolean
shortcut. Dafny emission must check operand definedness before using the result.

Only a known boolean `true` establishes a guard or condition. Python object
truthiness is disabled on evaluation results. Static validation declares variable
types before execution; a declared but unavailable variable is missing evidence,
whereas an undeclared variable is a language error.

Runtime values do not encode branch choice, provenance, or proof status. Those
remain explicit in session configurations, evidence references, and verification
reports. A value being equal to a prior result is not evidence of derivation.

Tool contracts refer to the input record as `args` and, in postconditions only,
to the output as `result`. Conditions must be boolean and are type-checked when
the tool is declared. Tool definitions contain no executable client or function.
An executor receives a separate mutable copy of the authorized arguments.

Effect metadata names resource groups read or written by a tool. The default is
unknown/all resources (`*`), so omitting metadata cannot promise purity. Explicit
empty groups describe no reads or writes. Resource groups are conservative: a
write can invalidate observations of an entire group until more precise resource
identities are supported.

Plan states explicitly select ordered or nondeterministic branch semantics.
Ordered branches stop evaluating guards after a true condition; an earlier
unknown or error cannot enable a later branch. Nondeterministic choices evaluate
all their guards and retain every enabled alternative. This control-flow rule is
separate from strict boolean expression evaluation inside an individual guard.
Accepting states carry a typed result; halted states do not claim successful
completion. Transition and state IDs remain stable within a plan revision.

Validation rejects cycles, missing graph references, unreachable graph states,
nonterminal dead ends, duplicate IDs, unknown tools, and mismatched signatures.
Plan inputs are immutable; tool results and sequential updates bind declared
locals. A variable must be defined on every graph path reaching its use. Each
incoming transition participates separately, even when two edges have the same
source and destination. Guard infeasibility is not used to excuse missing
definitions at this stage. Validation is independent of policy presence and
does not establish a proof of contracts or policies.

Finite `ALL` and `ANY` quantifiers bind a fresh variable over a typed sequence.
Predicates must be boolean; shadowing an existing declaration is rejected.
`ANY` over an empty sequence is false, and `ALL` over an empty sequence is true.
Correlated nested quantifiers can relate action arguments and sequence indices,
so a later action cannot use an unrelated or later observation as a prerequisite.
Missing predicate evidence follows the same three-valued logic as boolean
operations. All evaluated predicate instances must be defined, even when another
instance supplies a decisive witness. Quantifiers execute no user callbacks.

Specifications declare checks before a call, after a call, at completion, or a
combination of those phases. Policy formulas use three roots: `task` contains the
typed session context; `attempts` and `results` contain a sequence for each
registered tool ID. An attempt exposes `args` and an integer `index`; a typed
successful result additionally exposes `result` with the same index. Attempted
calls therefore remain expressible even if no successful result exists. All
registered tool logs exist from the start as empty sequences. Unknown tool
references are configuration errors, not grounds to skip an obligation.

Policy applicability is application-wide when its task-type list is empty;
otherwise it names specific task categories. Task types reference required
policy sets and relevant plans and declare the schema of their immutable context.
A policy may document a rule without a formal formula, but this does not create
an enforcement guarantee; admission and coverage must expose that missing check.

Configuration loading snapshots component declarations, validates plan structure
and policy formulas, and resolves task references. Application-wide policies are
always included; a task must explicitly reference every set containing policies
declared applicable to that task. Conflicting definition IDs are rejected, while
identical definitions can be shared. Canonical fingerprints include content,
declared versions, task contexts, and the language version. Provider collection
mutation cannot alter an existing snapshot, and changing content invalidates its
fingerprint even if a version was not incremented. Registration does not verify
plans or certify unformalized rules.

The flat-plan machine expands pure transitions without consuming tool events.
Matching returns all eligible alternatives and unresolved alignments separately;
it is not authorization to dispatch a tool. Advancing a candidate consumes one
result and checks its tool contract, then applies sequential updates. Only a
separate closure operation follows pure routing. This prevents one event from
completing two identical successive calls. Equivalent configurations may share
one auditable path, while different values, derivations, or observation dependencies keep them
separate. Resource limits raise an explicit incomplete-tracking error.

Observation dependencies identify which returned values must be invalidated after
a relevant write. They do not certify that an agent derived an argument from a
particular result. Invalidation removes stale bindings and retains completed path
evidence. [Checked derivations](provenance.md) record specific result fields and
typed computations separately from freshness. [Historical reconciliation](historical-evidence.md)
requires host-checked evidence about the original event time and replays all
frontiers under the same alignment convention.

Calls have host-visible IDs and frozen alignment intent. Outcomes distinguish
success, failure, uncertain effects, and invalid/unrepresentable results. An
unsupported tool result becomes a reportable invalid outcome, so constructing an
external callback does not lose the pending call. A trace view requires contiguous
indices and unique call IDs; callback deduplication must happen before appending
history. Failed and uncertain executions remain in attempt logs. Invalid outcomes
or results with the wrong declared type produce a trace error instead of silently
disappearing from policy evaluation. A proposed call can be evaluated as a
tentative attempt without being added to actual history.

Frontier preparation pins the request and current revision. Commitment accepts
only the matching request/revision, records the actual event once, and advances
all matching successors atomically. Identical callbacks are idempotent; conflicting
duplicates and stale tickets are errors. Failed or uncertain outcomes do not
complete steps. Explicit deviations retain control positions but still invalidate
observations affected by writes. Unknown alignments retain their historical
configuration and subsequent events for reconciliation; they cannot witness
completion. Tracking errors and resource limits retain the actual event, expose
coverage, and prevent plan acceptance. Failed accepting postconditions remain
visible as completion diagnostics. Replacing a tracker can retain prior history
without treating old calls as new plan progress.

The common check layer reports satisfied, violated, pending, uncheckable, and
error outcomes. A check scheduled for another phase is pending and explicitly
not required at the current phase; an active unknown/error blocks authorization.
Unformalized applicable policies remain uncheckable. Tool argument and result
schemas are checked even when contracts are constant true. Every applicable
formula is reevaluated at each declared phase: passing a before-call check never
removes a required result check. A failed tool call activates no successful-return
postcondition, but its attempt still participates in policy checks.

Sessions serialize authorization and callback processing, including calls from
multiple host threads. A ticket binds a session, exact request, history position,
and plan revision. Only one call may be pending; plan replacement waits for its
outcome. Duplicate callbacks return the original feedback and cannot append history
or advance again. Contract and policy violations observed after execution remain
visible across plan replacement. A tracking limit can be recovered by installing
new guidance without erasing actual history or policy breaches. Uncertain writes
block further writes and completion while allowing policy-permitted read-only
inspection. There is no automatic retry of uncertain writes.

The `install_unverified_plan` API explicitly admits structurally checked
guidance with runtime enforcement. It makes no static proof claim. Completion reports plan
acceptance separately from policy satisfaction and denies completion while a call
is pending, a required check is unresolved, or an actual violation remains.

The Dafny expression translator emits both a value and its evaluation
prerequisites. Index bounds for every strict operand must be established even
inside a false conjunction or an existential predicate with another witness.
Quantifier prerequisites cover every source element. User identifiers become
generated record fields and symbols; string literals are escaped as Unicode
scalars, and unsupported surrogate literals produce a translation error.
Concrete-result agreement and error rejection are checked against real Dafny
when `SOTERIA_DAFNY` or a `dafny` executable is available.

Verification reports preserve the source, complete obligation manifest, explicit
assumptions, premise fingerprints, backend version, timing, and diagnostics. The
initial runner targets Dafny 4.10 and permits diagnostic warnings while requiring
a successful exit and passing structured results for every generated method.
Missing logs, omitted methods, and unsupported versions are errors. A failed or
timed-out proof is unknown, not a validated counterexample. Unsupported obligations
remain in the report even if every supported assertion verifies. For now, a failed
verification unit conservatively leaves all its supported obligations unknown;
the runner does not infer individual success from the absence of an error message.

Dafny trace construction mirrors runtime trace views: every registered tool has
an initialized log, a proposed call adds an attempt before policy checking, and
only a successful typed result adds a result row. The same monotonically increasing
index correlates both rows. Concrete prior history, including failed attempts, is
part of the initial proof state. A real-Dafny regression compares generated logs
with the runtime view before and after a successful callback.

Flat-plan generation proves all enabled nondeterministic routes and preserves
ordered guard evaluation. Nonblocking requires guard coverage for every reachable
valuation; a guard being satisfiable is insufficient. Generated failure branches
retain attempts and check after-call policies before halting. Accepting branches
check plan postconditions and finish policies. Successful tool contracts are
explicit assumptions, never silently promoted into guarantees about implementations.
The proof is for concrete task inputs and initial history; arbitrary deviations
and tool termination are outside its claim. Runtime checks still apply to every
actual action and can block execution despite a conditional static proof.

Quantifiers over trace logs of known length are expanded over every row. The
translator asserts the actual length before using this specialization; incorrect
length hints cannot hide omitted rows. Lengths are maintained separately for each
control-flow alternative and for attempted versus successful calls. Other finite
sequences retain quantified Dafny formulas. Expression expansion has an explicit
4,096-term limit and never truncates a formula to fit.

Every requested specification/phase appears in the manifest. A phase with no
modeled checkpoint is explicitly described as vacuous; a required finish witness
for an absent tool is still emitted and fails. An expansion or nesting limit
aborts generation, never verifies a prefix. Generated source records the complete
expansion count and configured cap; the cap does not truncate verified behavior.

`session.verify(plan, bindings)` issues an artifact through its trusted verification
service. `install_plan(artifact, bindings)` requires complete proof coverage and
exact configuration, plan, task, input, context, history, language, and backend
premises. A copied, altered, foreign, or stale artifact cannot establish admission
authority. Receipts are process-local; importing serialized proof claims requires
reverification. Bounded caches key complete premises before source generation,
including source maps, library content, semantic versions, generation bounds and
trusted runner settings. Identical concurrent requests share generation and
verification; independent keys use a bounded worker pool. Errors and unknown
results remain retryable. Custom runners must be thread-safe or use
`VerificationService(max_workers=1)`, and expose mutable settings through
`cache_key()`; changes to the built-in executable identity or timeout invalidate
cache entries. Receipt checks remain process-local and compare object identity.

The installed static proof is conditional on its modeled path. The session exposes
`proof_applicable`, which becomes false after a deviation, failure, uncertainty,
contract breach, or tracking error. Runtime enforcement continues independently.
Reverification uses the full actual history and plan replacement preserves any
actual violations. Explicit unverified admission always clears proof applicability.

Local executors declare `ToolBinding` entries with exact tool IDs, parameter
schemas, and result schemas. Missing, duplicate, additional, or incompatible
bindings are configuration errors. `CallableExecutor` adapts ordinary Python
functions; `MediatedExecutor` invokes the same session hooks used by an external
host. A rejected call never dispatches. Mutable arguments are copied for the
implementation, and results are frozen before entering history. Ordinary exceptions
become uncertain outcomes; cancellation is recorded as uncertain before propagating.
An adapter may use `ToolFailed` only for a known failed outcome. No path retries
automatically or bypasses completion checks.

Next-action views group only equal tool IDs and complete typed arguments while
retaining all matching routes internally. Different arguments remain distinct,
unknown guards never become suggestions, and enabled pure routing is closed
before rendering. Short action references retain the full arguments internally;
they are stable while current and are never recycled after removal. A suggestion
is not authorization: selecting it still requires the normal before-call checks.

Guidance rendering uses a host-supplied token counter or the documented estimate
`ceil(UTF-8 bytes / 4)`. Every returned envelope fits its budget. Large arguments
become explicit references; a large action set becomes a counted index with a
retrieval reference. Both layouts set `needs_expansion` rather than silently
omitting required context. A budget too small for status metadata raises an
explicit error. Deltas name the exact prior rendered cursor, including its layout;
different budget layouts have different cursors. An evicted or unknown cursor
receives a fresh snapshot. These counts describe prompt material, not API usage.

Evidence retrieval selects exact record fields or sequence occurrences. Explicit
pages report their offsets, total size, and next offset; duplicate values retain
separate positions. Oversized requests return expansion metadata without a value
or a next-page cursor, so a client cannot mistake an undelivered page for progress.
Full immutable evidence remains available to semantic checks regardless of what
was rendered. Invalid paths and budgets too small for metadata fail explicitly.

`session.guidance(budget, cursor)` connects these views to the live frontier and
completion checks. `action_request(action_id, call_id, cursor)` resolves full typed
arguments from a current proposal without asking the model to repeat them; the
request still goes through authorization. Pending calls, committed outcomes, and
plan replacement advance the guidance state and invalidate prior selections.
Foreign-session cursors cannot resolve actions. `retrieve` resolves current action
or snapshot references with their cursor, while `event:<call_id>` references remain
valid across plan replacement. An event is historical evidence, not a promise of
freshness or a certified argument derivation.

Usage accounting distinguishes planning, execution, and repair model calls. Input
counts include cached input, which is reported separately without being counted
twice. Efficiency divides tokens from **all attempted tasks** by completed,
conformant tasks and reports success rate and per-attempt totals alongside that
ratio. Missing usage remains missing; it cannot become a zero-cost call. A ratio
is unavailable with no conformant completions, incomplete usage, or a mixture of
estimated and provider-reported counts. Retrievals, blocks, violations, actual
tool calls, frontier peaks, and incomplete tracking events are separate metrics.

The optional `agent/` interface accepts structured action selection, proposed tool
calls, retrieval, replanning, and finish decisions from a host-supplied provider.
Natural-language claims of successful tool execution are not decisions or evidence.
Its observation payload carries the guidance wire message without serializing a
second copy of the reconstructed view. Task context is retrievable through the
stable `task` reference. Effort limits cover turns, replans, retrievals, repeated
blocks, and model tokens; adapters receive the remaining token allowance. Actual
provider usage must include all system instructions and conversation material.

`Agent.run(session)` is the optional bounded reference loop. It selects action
references through the public API, routes local or host-supplied execution through
the same session lifecycle, verifies requested plans before installing them, and
checks completion deterministically before requesting another decision. Host
configuration alone can permit explicit unverified plan admission. Premature
finish decisions become feedback and never successful outcomes. Pending callbacks,
actual breaches, and uncertain writes return control to the host without further
model calls. Usage is recorded even for decisions rejected by a token or effort
limit. With an active token limit, missing usage stops execution; reported totals
are checked after each response, and adapters must cap requests using the supplied
remaining allowance. Tracking, rendering, and completion introduce no model calls.

Language version 2 adds computed record construction, singleton sequences, and
typed sequence concatenation. Record construction evaluates every field strictly,
including fields later excluded by projection; missing evidence or errors cannot
be hidden in an unused field. Concatenation preserves duplicate occurrences and
requires equal element types. Concrete evaluation, canonical encoding, and Dafny
translation agree on these constructs. The language version participates in
configuration and proof fingerprints.

Scoped expression substitution replaces free variables simultaneously and renames
quantifier binders to avoid capturing inserted variables or shadowing the caller's
schema. This supports passing computed argument records between plan scopes while
preserving the meaning of predicates and leaving source definitions immutable.

`Invoke` names a registered subplan separately from a tool call. Structural checks
validate its arguments and return binding against the declared plan signature.
Libraries may depend on one another, but recursive dependency cycles are rejected
before execution. Registration remains a declaration, not a proof of the subplan's
contract. Hierarchical execution additionally requires scoped compilation and
contract checks at invocation boundaries.

Language version 3 distinguishes accepting, normal-halt, and integrity-error
terminals. An integrity error cannot return from a subplan or witness completion,
and an enabled error path prevents a universal static proof. At runtime, a rejected
interpretation remains visible in completion's `path_issues`; a distinct fully
evidenced accepting witness may still complete if all actual-history obligations
hold. Path rejection is separate from an actual tool or policy breach, which
continues to block the entire session.

Scoped compilation inlines registered subplan bodies into distinct control and
variable scopes for each call site. Origin records map compiled states back to
their source plan, invocation path, and contract boundary. Entry and return
contracts route failure to explicit integrity outcomes; a normal child halt does
not return to its caller. A child that never returns can make a continuation
graph-unreachable, but no guard alternative is discarded. Compilation limits
reject the whole graph rather than admitting a prefix.

Invocation contracts use a private immutable snapshot of the original arguments.
These compiler-created snapshots remain available after a write invalidates the
world observations from which an argument was derived. Ordinary variable bindings
still expire normally, so retaining contract inputs does not refresh stale guards.
Source plans cannot designate arbitrary variables as invocation snapshots.

By default, verification and session admission use the same scoped compiler. Artifacts remain
bound to the original candidate, immutable library definitions, and compiler
version. Reports include maps from generated assertions to control states and
from those states to source scopes and contract boundaries. Sessions expose their
original `plan` and immutable `compilation` for inspection. Inlining checks complete
subplan bodies against the same global trace; it neither assumes unproved subplan
contracts nor creates separate copies of actual execution history.
## Finite iteration

`ForEach` invokes a registered body over a typed sequence in order. Its item and
zero-based index names are scoped to body arguments and cannot shadow plan
variables. Each occurrence has its own invocation identity, including duplicate
values. A body result is appended only after successful return and checked
postconditions. The caller receives the result sequence and transition updates
only after the entire collection returns; a halted body never returns a prefix.

The compiler snapshots the collection value and unrolls the declared `max_items`
bound into the same acyclic graph used by runtime tracking and Dafny. Before any
body executes, a checked boundary requires the collection length to fit the
bound. Exceeding it is an integrity failure, not successful prefix processing.
Zero is permitted for empty collections. Compilation and frontier resource limits
remain explicit failures without partial admission.

The collection and returned aggregate retain ordinary observation dependencies.
Writes that invalidate their source evidence can leave iteration unresolved;
snapshotting a value does not certify that the world it describes is unchanged.
The full history still records already completed occurrences.

## Checkpoints and replay

`session.checkpoint()` captures immutable, versioned data with the complete
frontier, deferred historical alignments, actual history, pending ticket,
violations, unresolved effects, and admission/authorization/outcome journal.
`engine.restore_session(checkpoint, task_type=...)` requires the same pinned
configuration, task type, language/compiler versions, and frontier resource limit.
It rebuilds the session through the normal admission and call hooks, then checks
the entire reconstructed semantic state against the saved state. Saved proof
flags do not grant authority: verified admissions are reverified at their original
history prefixes, using the exact proof cache where available.

Replay never dispatches a tool. A pending ticket remains pending, accepts its
original external callback, and blocks another dispatch; completed callbacks
remain idempotent. Guidance cursors are invalidated on restoration. A new plan
still starts with new progress while retaining all actual history and obligations.

Checkpoints contain evidence and must come from host-trusted storage. Structural
validation and equality checks detect inconsistent data, not a fabricated history
rewritten consistently by an attacker. Hosts must transfer exclusive ownership
before resuming: this in-process interface supplies neither distributed leases
nor an exactly-once guarantee for external tool effects.

## Explicit decisions

A plan-owned `DecisionSpec` declares typed input parameters, an output type, and
pre/postconditions over `args` and `result`. `Decide` supplies its arguments and
an optional result local. The same decision ID must have the same specification
where used. Deterministic computations can use ordinary expression updates;
opaque model computations require explicit `DecisionBinding` submission through
`session.record_decision`.

Inputs must match an enabled decision's complete typed arguments. Invalid types,
failed conditions, unknown eligibility, and unmatched arguments do not advance
the frontier. A validated value advances all matching alternatives once; repeated
decision steps need distinct IDs, and exact duplicate submissions are idempotent.
Unknown competing alignments remain deferred. Outputs inherit input observation
dependencies for freshness. Pure routing and return contracts run afterward.

Decision records and path identities are separate from actual tool events; they
cannot invent attempts, successful calls, or external effects. Pending tool calls
block new decisions. Guidance supplies compact action and specification references,
and full specifications/results can be retrieved within a budget. Replay validates
decisions in their original positions and restores duplicate handling.

Dafny quantifies over every output satisfying the declared decision conditions.
Those conditions are explicit assumptions checked before runtime use; the proof
does not guarantee that an opaque computation terminates or produces a valid
answer. A weak specification establishes only its stated guarantees. Neither
equal values nor an agent explanation certify derivation or a fact about the world.

External evidence must fit canonical serialization, with a maximum nesting depth
of 128 and the Python process's integer-to-decimal conversion limit. Requests
that cannot be recorded are rejected before dispatch. Unrepresentable tool
outputs become explicit `INVALID` outcomes so the actual call is still recorded,
its pending ticket is cleared, and completion remains blocked. These are resource
and representation limits, not successful interpretations of truncated evidence.

## Review fixes: alignment, evidence, and residual guidance

An unresolved pure route creates a possible event alignment only if the requested
tool or decision can be its next observable action. The machine precomputes this
structural overapproximation through pure edges, stopping at the first call,
decision, or terminal on each path. Guards do not falsely establish feasibility.
A tool that exists only after another observable action remains a deviation at
this point. Genuine possible matches retain the existing global `auto` deferral
and historical reconciliation rules; `off_plan` behavior is unchanged.

Guidance offers only argument recipes materializable against the current session
history. The authorization resolver preflights complete transitive derivations,
including recipes of still-bound variables. Policy and contract checks still run
at authorization, so materializability is not itself dispatch permission. Boolean
simplification preserves strict expression errors and does not turn an unused
source into a provenance guarantee.

`residual` is a shared future graph rooted in live and deferred configurations.
Each root includes its stable configuration identity and evaluated current guard
statuses; deferred roots remain explicitly unresolved. Future state edges retain
guards, calls/decisions, updates, ordered or nondeterministic alternatives, and
terminal outcomes. They do not receive current action IDs and do not predict that
a future guard will hold. Compiled invocation scopes expose subplan and iteration
occurrences for collapsing or expanding structure without enumerating paths.

`remaining` records the task description, root plan postcondition, outstanding
completion checks, acceptance requirement, and global completion policies. These
are requirements, not invented task guarantees, and survive branch pruning.
Retrieve these views with `session.retrieve("residual", cursor=...)` or
`session.retrieve("remaining", cursor=...)`; ordinary field selection, pages,
exact budgets, cursor invalidation, and replay semantics apply. Compact guidance
uses explicit references when the future graph does not fit. Building a view
never mutates tracking or advances execution.


## Review fixes: verification state and checking costs

Dafny carries availability and observation dependencies alongside each local.
Arguments and guards are checked before dispatch. Successful result binding and
transition updates occur before writes invalidate older intersecting observations;
the writing call's own result remains new evidence. Guards, updates, decision
inputs, returns and contracts require the same usable values as runtime.
Wildcard effects and transitive dependencies participate in invalidation. Compiler
argument snapshots retain only their intended immutable contract role. Unknown
Boolean operands follow the three-valued evaluator; eager expression errors cannot
be hidden behind a decisive operand. Backend version changes invalidate old proofs.

Large acyclic graphs use one symbolic block per state. Control-flow joins retain
incoming values, history, availability and lineage; only shape facts shared by all
predecessors can specialize quantifiers. Small policy-bearing graphs may use
bounded path specialization (at most 512 estimated visits) to preserve solver
performance for concrete finite logs. Above that fixed threshold, shared blocks
avoid exponential suffix duplication. Generation caps still reject the whole unit.

`PolicyChecker` caches immutable schemas/applicability and maintains separate
validated attempt/result logs. Pending calls are overlays and never advance the
index. Formula results are reused only when every referenced log is unchanged;
whole-log references conservatively depend on the whole corresponding view.
Provenance requirements are independently rechecked at original authorization
cutoffs. Invalid history stays an error. Sessions and verifier prefix checking use
this index, preserving every historical violation. The stateless complete-history
checker remains a differential oracle. Empty or not-yet-active policy sets do not
scan history. Arbitrary quantified formulas still require full evaluation when
affected; no constant-time guarantee is made.

Within one expression evaluation, successful structural checks of canonical
immutable record bindings are reused by value/type identity, up to 4,096 entries.
Strong references prevent identity reuse, and the memo is discarded after that
evaluation. Mutable external inputs are still read and frozen on every use;
value/type subclasses, including nested subclasses, remain uncached. Every
predicate and operand is still evaluated, preserving eager errors and missing
evidence. This removes repeated validation of the same whole trace binding inside
nested quantifiers; it does not change their logical complexity or freshness.

`Soteria(modular_verification=True)` (or `VerificationService(modular=True)`) enables
certified subplan contracts for read-only, policy-free invocation contexts. Each
child body is independently proved for **all typed inputs satisfying its
precondition**, with complete configuration/content/backend dependencies. Repeated
invocations and subsequent parent verifications reuse the certificate. Call sites
prove the precondition, retain original argument values, and instantiate the
certified return contract. Results conservatively inherit input dependencies and
all child read resources; halts and execution failures have no return. Runtime
continues to execute the original scoped body and checks its contracts. Reports
identify certificates, scope, outcomes, effects, and source invocation paths.
Writing or opaque-decision children, unproved summaries, and any applicable policy
fall back to body inlining. No independent child proof establishes an arbitrary
cross-boundary trace or value-flow guarantee.

`analyze_reachability` in `soteria.verification.reachability` separately checks
existential state inhabitation under `concrete_session` or `parameterized_inputs`
scope. It includes guards (with ordered exclusions), contracts, updates, and
freshness along successful contract-respecting paths. Unreachability requires a
separate proof of the existential predicate's negation; solver failure alone is
unknown. Source mappings distinguish authored states from synthetic integrity
boundaries. This analysis does not replace universal nonblocking or policy checks,
and parameterized feasibility does not imply every branch is feasible for one
concrete task. Path limits are explicit unsupported coverage.

Set `Soteria(reachability_scope="concrete_session")` or
`VerificationService(reachability_scope="parameterized_inputs")` to require that
coverage at admission. Every required authored nonterminal and entry predicate
receives a manifest result, including inconsistent entry assumptions. Strict
artifacts bind the analysis scope and limit in their premises. Ordinary safety
proofs retain their existing scope and make no state-inhabitation claim.
