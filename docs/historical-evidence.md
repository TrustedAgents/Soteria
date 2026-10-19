# Deferred alignment and historical evidence

An unresolved guard or argument never grants progress. The tracker retains the
pre-event interpretation and subsequent call/decision timeline. A later current
lookup cannot establish what was true at the original event time.

Hosts with authoritative historical data can install a
`HistoricalEvidenceChecker` through `Soteria(historical_checker=...)`. This is an
explicit trusted application interface, comparable to implementing a tool's
declared semantics. The checker must validate the exact fact, variable, and
original history prefix against versioned data or authenticated receipts. Model
assertions and a boolean supplied by the agent are not evidence. Applications
without this capability leave the interpretation unresolved or replace the plan;
the default supplies no historical checker.

A `HistoricalBinding` names an ID, the one-based call/decision ordinal in the
current plan's progress timeline, `configuration_id(configuration)`, a missing
declared variable, and an `EvidenceExpression` referring to actual successful
tool results. An optional immutable receipt carries application-specific checking
data. The checker receives the claim, a `HistoricalTarget` including the original
`after_call_index`, the independently evaluated result, configuration snapshot,
and complete actual history. It must return `HistoricalValidity(reads=...)` or
reject the claim. The resource groups describe the historical fact's dependencies,
which may differ from the archive tool's own resource groups.

`session.reconcile_history(claims)` resolves and checks every new claim before
publishing changes. It replays the **entire** plan progress timeline with all
frontiers together. At the specified point, a claim can fill a missing typed
binding in the exact named configuration. It cannot overwrite an established
binding, invent a call, change a recorded decision, or alter an alignment flag.
Pure closure and normal global `auto` matching then apply. This avoids independently
replaying a deferred path as if another path's known match had never occurred.

Historical facts acquire separate observation dependencies immediately at their
original target point. All subsequent intersecting attempted writes invalidate
them, including writes before the historical receipt was collected. Replay uses
the original limits and rejects a result with incomplete or erroneous tracking.
Failure leaves the original session intact. Valid claims need not eliminate every
deferred interpretation; acceptance still requires a fully evidenced witness.

Calls, policy history, latched breaches, and uncertain effects are unchanged.
Reconciliation does not authorize a retry of an uncertain write and does not
restore the applicability of an earlier conditional proof. Claims are journaled;
duplicate deliveries are idempotent and conflicting IDs are rejected. Call IDs
allocated internally for historical observation dependencies are reserved within
the session to prevent collisions with future callbacks.

Checkpoint format `soteria.session.v4` pins the checker's namespace and version.
Restoration requires that checker, revalidates receipts, and compares reconstructed
facts, dependencies, frontier, and journal with the saved state. Hosts must keep
checker semantics stable under a version and store checkpoints in trusted storage.
This interface does not authenticate arbitrary storage or provide distributed
ownership. See `tests/test_historical_sessions.py` for an archive-backed checker
example and rejection cases.
