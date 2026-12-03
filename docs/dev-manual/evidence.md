# Evidence and provenance

Equal values do not prove where a value came from. When a policy cares that an
argument was taken from a particular result, the call must carry a checked
derivation.

## Argument provenance

An `EvidenceExpression` is a typed expression whose free variables refer to
specific recorded results and field or index paths (`ResultReference`). Soteria
resolves the references, checks schemas and contracts, evaluates the expression
and dispatches the computed arguments.

```python
request = session.derive_call(call_id, "app.email", recipe)
authorization = session.before_call(request)       # rechecks the recipe and freshness
```

Guided actions selected by ID build their recipes internally, so derivations and
full results never pass through the model's prompt. Ordinary requests without a
derivation are still accepted, but cannot satisfy a provenance requirement.

A specification declares the requirement with `ArgumentSource`:

```python
Specification(
    "app.delivery.source",
    literal(True),
    argument_sources=(
        ArgumentSource(
            tool="app.email", argument_path=("address",),
            source_tool="app.lookup", result_path=("email",),
        ),
    ),
)
```

Every attempted call of the target tool needs at least one matching source at the
specification's phases.

- Field copies and constant-index projections need no permission. Arithmetic
  needs `transformations=(Operator.ADD, ...)`.
- A literal that happens to be equal acquires no origin, and a field cannot borrow
  the origin of a sibling field.
- References cannot point forward, or at failed, invalid or contract-violating
  results.
- `fresh=True` (default) requires that no later write invalidated the source.
  `fresh=False` allows inspecting historical origins; new derived requests still
  need fresh observations.
- Dynamic indices, constructed sequences and quantified lineage are **uncheckable**
  when provenance is required; the evaluator still supports them otherwise.

Derivations are immutable graphs of computations in topological order (at most
4,096 nodes), so repeated sub-computations are shared rather than copied. They
survive checkpoints and replay. Policy checks over history use each call's
original pre-call prefix: a later write does not retroactively invalidate a
derivation that was valid when the call was made.

Statically, Dafny tracks origins for the same structural fragment: record fields,
constant indices, assignments, permitted operations, branch-specific values, and
inlined sub-plan inputs and returns. A policy that depends on an unsupported
derivation cannot be admitted on the verified path. Sub-plan certificates carry no
value provenance, so tasks with such policies inline their sub-plans.

## Historical evidence

An unresolved guard or argument never grants progress: the tracker keeps the
interpretation at the time of the call and the events since. A lookup made later
cannot establish what was true at that time.

A host with authoritative historical data can install a
`HistoricalEvidenceChecker` with `Soteria(historical_checker=...)`. This is a
trusted application interface, like implementing a tool's semantics. The default
has none, and then deferred interpretations stay unresolved or the plan is
replaced.

A `HistoricalBinding` names an ID, the one-based position in the plan's progress
timeline, the configuration (`configuration_id(...)`), a missing declared
variable, and an `EvidenceExpression` over actual successful results, with an
optional receipt. The checker receives the claim, a `HistoricalTarget`, the
evaluated value, the configuration and the full history. It returns
`HistoricalValidity(reads=...)`, naming the resource groups the fact depends on,
or rejects the claim. Model assertions are not evidence.

`session.reconcile_history(claims)` checks every claim, then replays the whole
progress timeline with all frontiers together. A claim may fill a missing binding
at its point; it cannot overwrite a binding, invent a call, change a decision or
alter an alignment. If anything fails, the session is unchanged. Claims are
journaled; duplicates are idempotent and conflicting IDs are rejected. Historical
facts are invalidated by every later intersecting write, including writes before
the receipt was collected. Reconciliation does not authorize retrying an uncertain
write.

Checkpoints pin the checker's namespace and version, and restoring revalidates
receipts. `tests/test_historical_sessions.py` has an archive-backed checker.
