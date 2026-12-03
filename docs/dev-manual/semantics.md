# Semantics

This chapter states what Soteria's checks mean. Runtime evaluation and the Dafny
translation implement the same semantics; differential tests keep them in step.

## Values

Values are exact integers, booleans, strings, unit (`None`), finite sequences and
records with exactly their declared fields. Tool inputs and outputs are copied
into deeply immutable values. Equality is typed: `True` and `1` differ, also
inside collections. Serialized evidence is limited to nesting depth 128; a value
that cannot be recorded is rejected before dispatch, or becomes an `INVALID`
outcome when a tool returns it.

## Expressions

Evaluation returns a value, a set of missing variables, or an error. Missing
evidence is distinct from `None`.

- **Three-valued booleans.** `False and unknown` is false, `True or unknown` is
  true; other combinations with unknown stay unknown. Only a known `True`
  establishes a guard or a condition.
- **Strict evaluation.** Every operand is evaluated, so an error is never hidden
  by a decisive operand: `False and xs[5]` is an error when `xs` is shorter. The
  same holds for every element of a quantifier and every field of a constructed
  record.
- **Indices** must be in range and non-negative.
- **Quantifiers** `all`/`any` range over finite typed sequences. `any` over an
  empty sequence is false and `all` is true. They run no user code.
- A declared but unavailable variable is missing evidence; an undeclared one is a
  language error.

## Plans

A plan is an acyclic graph of states. Validation rejects cycles, missing or
unreachable states, non-terminal dead ends, duplicate IDs, unknown tools and
mismatched signatures. A local must be defined on every path that reaches its use.

- **Ordered branches** (`if`/`elif`/`else`) stop at the first true guard. An
  earlier unknown or erroneous guard does not enable a later branch.
- **Nondeterministic branches** (`choose`/`option`) keep every enabled
  alternative.
- **Terminals** are accepting (with a typed result), halting (a refusal, never
  completion) or integrity errors (cannot return from a sub-plan or witness
  completion).
- **Sub-plans** are compiled into separate control and variable scopes at each
  call site. Entry and return contracts are checked at the boundary; a child halt
  halts the parent.
- **`foreach`** unrolls up to `max_items` occurrences. The caller receives the
  result list only after every occurrence returns; a halted body never returns a
  prefix.

## Tracking actual calls

The tracker keeps the frontier: every plan configuration consistent with the
actual history. An actual call advances every configuration whose next action it
matches, checking the tool contract and applying updates; then pure routing is
closed. One event never completes two identical successive calls. Equivalent
configurations share a path; different values, derivations or dependencies stay
separate. Exceeding the frontier limit is an explicit tracking error, never a
silent prune.

When a guard is unknown at the time of a call, the alignment is deferred: the
configuration and later events are kept for reconciliation and cannot witness
completion until resolved (see [historical evidence](evidence.md#historical-evidence)).

### Freshness

Each bound value records the observations it depends on. A write invalidates
earlier observations of the resource groups it writes, including failed and
uncertain writes, and including values computed from them. A plan that needs such
a value must read again. The writing call's own result remains usable. Unknown
effects (`*`) conflict with everything.

## Checks

Each check reports `satisfied`, `violated`, `pending`, `uncheckable` or `error`.

- A check scheduled for a later phase is `pending` and does not block now.
- A check required at the current phase blocks unless it is `satisfied`:
  missing evidence, an error or an uncheckable rule all refuse the call or the
  completion.
- An applicable policy without a formal specification is `uncheckable`.
- Argument and result types are checked even when contracts are `True`.
- Every applicable formula is evaluated at each phase it declares; passing before
  a call does not remove the after-call check.
- A failed call has no result, so it activates no postcondition, but its attempt
  is in the `attempts` log for policies.
- A violation observed after execution is a breach. Breaches survive plan
  replacement and block completion.

## What a proof covers

`session.verify` proves, for the concrete task inputs and history so far:

- every enabled path of the plan, every nondeterministic alternative;
- no path blocks: guards cover every reachable valuation;
- every tool `requires` holds at its call, assuming earlier `ensures`;
- every policy holds where the runtime monitor checks it;
- every accepting state meets the plan postcondition and every finish policy;
- values used by guards, arguments and contracts are available and fresh.

Placement follows the formula's shape. A *prefix-closed* formula (one that holds
on every prefix of a trace it holds on) is asserted once at each terminal state
over the whole path. Other formulas are asserted at their declared call
boundaries, including on failure branches. Halting states do not check finish
formulas, since a refusal does not complete the task.

The proof assumes tool contracts, decision contracts and
`contract_satisfiability`: when a tool's precondition holds, some result
satisfying its postcondition exists. It does not cover deviations from the plan or
tool termination. Runtime checks still apply to every call and can block
execution despite a proof.

### Reports

A `VerificationReport` keeps the generated source, the complete obligation
manifest (each specification once per placement), assumptions, premise
fingerprints, backend version, timing and diagnostics. Obligations the translator
does not support stay in the manifest as unsupported.

A unit that does not verify leaves every obligation in it `unknown`. A failure
the verifier reports is attributed to its obligation, policy rule and plan source
line as a repair hint; it is not a validated counterexample. A timeout is an
unattributed failure. Expansion limits (4,096 emitted terms per expression)
reject the whole unit rather than verifying a prefix.

### Caching

Proofs are cached by their complete premises: configuration content, task, inputs,
history, language, compiler and backend versions, generated program and the
runner's identity. Complete proofs and deterministic rejections are cached;
timeouts and errors are retried. Compilation is shared between verification and
admission; every installation still starts new progress.

### Reachability

`analyze_reachability` in `soteria.verification.reachability` checks that states
can actually be reached, under `concrete_session` (these inputs) or
`parameterized_inputs` (some valid inputs). Unreachability needs a proof of the
negation; a solver failure is unknown. Set `Soteria(reachability_scope=...)` to
require this at admission. Ordinary safety proofs make no reachability claim.
