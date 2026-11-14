# Checked argument provenance

Tool arguments may carry an `EvidenceExpression`: a typed expression whose free
variables refer to specific recorded call results and field/index paths. Soteria
resolves these references, checks source schemas and tool contracts, evaluates the
expression, and dispatches the computed arguments. An equal literal has no source
origin. Unused source declarations are rejected.

`session.derive_call(id, tool, recipe)` constructs such a request. Authorization
rechecks the recipe against the current history. External adapters must dispatch
`authorization.ticket.request`; the local executor already does this. Selecting a
guided action by ID constructs the recipe internally, without sending derivations
or full tool results through the model prompt. Ordinary requests remain supported
but cannot satisfy policies that require provenance.

For example, an independently supplied `Specification` can declare:

```python
Specification(
    "app.delivery.source",
    literal(True),
    argument_sources=(
        ArgumentSource(
            tool="app.email",
            argument_path=("address",),
            source_tool="app.lookup",
            result_path=("email",),
        ),
    ),
)
```

Each requirement applies to every attempted call of its target tool at the
specification's checking phases. It requires at least one matching source; it does
not require that source to be the only input. Direct field copies and constant
index projections need no transformation permission. Scalar operations require an
explicit `transformations=(Operator.ADD, ...)` list. This certifies checked data
flow, not mathematical sensitivity: an allowed multiplication by zero still uses
its input. A field containing an unrelated literal cannot borrow the origin of a
sibling field. Dynamic indices, constructed sequence lineage and quantified
lineage currently produce an explicit uncheckable result when provenance is
required. The general expression evaluator still supports these expressions.

References cannot point forward in history or use failed, invalid, or
contract-violating results. Every later attempted write whose declared resources
intersect the source reads invalidates freshness, including failed and uncertain
writes. Policy checks over history use each target call's original pre-call
prefix: subsequent writes cannot retroactively invalidate a valid derivation.
`fresh=False` on a policy requirement permits inspection of historical origins;
new derived requests still require currently fresh observations.

Frontier equivalence includes derivations as well as values and freshness
dependencies. Pure computations, subplan arguments and return bindings propagate
recipes. Invalidating an observation removes its usable value but preserves the
historical derivation. Opaque decision results retain their validated contracts
and freshness dependencies; they receive no certified tool-result origin merely
because they equal an input. Checkpoints and replay retain derivations.

Dafny now tracks ghost origins for the supported structural/scalar fragment:
exact record fields, constant indices, assignments, permitted scalar operations,
branch-specific values, and inlined subplan inputs/returns. Sources retain their
specific call occurrence, tool, and result path. Each target argument is checked
at its original pre-call point, and the result is required at every configured
policy phase. Equal literals and opaque decision outputs acquire no tool origin;
decisive literal Boolean reductions cannot retain a discarded origin. Freshness
is checked separately for newly computed arguments.

Dynamic-index, constructed-sequence, and quantified lineage remain **unsupported
statically**. Unsupported derivations propagate conservatively through variables;
an affected policy cannot receive full verified admission. Historical requests use
their original authorization prefix and runtime provenance checker. Runtime
checks remain enabled for both verified and explicitly unverified plans. Modular
contract summaries do not claim cross-boundary provenance guarantees; such
policies retain complete body inlining.

Derivations now retain repeated computations as immutable, topologically ordered
nodes. A node can refer only to exact result leaves or earlier nodes; duplicate
names, cycles, forward/dangling references, unused claims, and graphs above 4,096
computations are rejected. Authorization evaluates each node once and rechecks
all transitive source freshness at the requested history cutoff. Lineage follows
shared nodes with memoization and deduplicates identical origins. Serialization
uses `soteria.evidence.v2` for shared graphs; legacy tree recipes remain readable.
A sequence of doubling assignments therefore grows linearly in serialized nodes,
without replacing sourced values with opaque literals.

Every published tool action recipe is preflighted by the same evidence resolver
used during authorization. A bound value whose recipe includes stale observations
is shown as requiring refreshed evidence. Boolean identities and empty quantified
sources may remove irrelevant dependencies only after the original strict
expression evaluator has checked for errors. Reduced literals acquire no source
origin; an unused observation cannot satisfy a provenance requirement.

Session checkpoints use `soteria.session.v5` because canonical tracked recipes and
alignment semantics changed. Earlier checkpoint versions are explicitly rejected;
their saved state is not silently accepted as equivalent. Hosts must use the
matching older implementation to inspect them, or start a fresh session and submit
revalidated evidence through the public APIs. New graph recipes survive ordinary
checkpoint/replay with their exact results and sources.
