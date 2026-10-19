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
    "app.delivery.source", literal(True),
    argument_sources=(ArgumentSource(
        tool="app.email", argument_path=("address",),
        source_tool="app.lookup", result_path=("email",),
    ),),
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

Dafny currently proves the value formulas and reports argument-origin requirements
as **unsupported statically** in every requested phase. Such a report cannot be
admitted as a full proof. A host may explicitly install structurally valid
unverified guidance and rely on the runtime checks; neither admission nor runtime
checking silently claims a static provenance guarantee.
