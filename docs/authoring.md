# Extending Soteria

Applications own four independent interfaces. `ToolCatalog` supplies typed tool
signatures, contracts, effects, and descriptions. `PlanLibrary` supplies reusable
application/task plans. `PolicySet` supplies rules with formal specifications.
`TaskType` selects relevant plans, required policy sets, and the typed task context.
Implement these protocols with ordinary objects exposing their declared fields;
registration validates and freezes definitions, and does not establish a proof.

The [batch audit package](../examples/batch_audit/) keeps these components in
separate modules and binds in-memory executable functions in `application.py`.
It uses the public `soteria` and `soteria.authoring` namespaces. Custom structural
types appear in tool and plan schemas and may be registered as `TypeDefinition`s.
Executors remain separate from declarations; `CallableExecutor` is one adapter,
while existing agents can implement the paired session call hooks themselves.

## Restricted Python plans

`soteria.authoring.parse_plan` accepts source containing one synchronous function.
It parses an AST directly into immutable plan objects; it never imports or runs
the function. Inputs require type annotations. Tool, subplan, and decision result
types are inferred; an empty sequence needs an annotation. Supported annotations
are `int`, `bool`, `str`, `None`, `list[T]`, and names from a host-supplied type map.

```python
parsed = parse_plan(
    """def run(items: list[Item]) -> list[bool]:
    approvals = foreach("audit.one", items,
        args={"item": item, "occurrence": index}, max_items=3)
    return approvals
""",
    plan_id="audit.all",
    tools={inspect_tool.id: inspect_tool},
    plans={item_plan.id: item_plan},
    types={"Item": item_type},
)
artifact = session.verify(parsed.plan, {"items": selected_items})
session.install_plan(artifact, {"items": selected_items})
```

Statements include local assignments, `if/elif/else`, `return`, `assert`, `pass`,
`halt()`, and declared actions. Inputs cannot be reassigned. Ordinary conditionals
retain their ordered priority. Explicit nondeterminism uses:

```python
with choose():
    with option(contact.email != ""):
        tool("contact.email", address=contact.email, message=message)
    with option(contact.phone != ""):
        tool("contact.sms", address=contact.phone, message=message)
```

Every enabled option remains possible until actual progress distinguishes it.
This syntax never makes ordinary `if` nondeterministic. Action helpers are
`tool("id", ...)`, `invoke("id", ...)`, `decide("id", ...)`, and
`foreach("plan_id", collection, args={...}, max_items=N)`. Tools and invocations
also accept one argument-record positional argument. `foreach` calls a registered
body with `item` and `index` scoped to the argument expressions; those names can
be changed with constant `item=` and `index=` options. Duplicate values retain
distinct indices. Exceeding the bound is an integrity failure before any iteration.

Expressions include typed constants, records, finite sequences, fields, indexing,
integer arithmetic, comparisons, `len`, `singleton`, `concat`, and finite
`all(predicate for x in xs)`/`any(...)` quantifiers. Boolean expressions follow
Soteria's strict definedness checks: an invalid index is an error even behind
`False and ...`. Negative indexing, floats, arbitrary calls, imports, dynamic
attribute execution, Python loops, comprehensions other than these quantifiers,
exceptions, defaults, decorators, and arbitrary Python execution are unsupported.

The parser returns `ParsedPlan(plan, source_map)`. Source positions are keyed by
source state IDs; compiler/Dafny source mappings refer back to those same IDs.
Errors include line/column positions. Parsing establishes structural validity;
verification and runtime admission remain separate operations.

## Contracts, policies, and explicit decisions

Use `parse_expression(text, schema)` or typed expression constructors for contracts
and specifications. Tool/plan/decision preconditions use `args`; postconditions
also use `result`. `trace_schema(tool_map, task_context_type)` supplies the schema
for policies over `task`, `attempts["tool.id"]`, and `results["tool.id"]`. Attempt
records contain arguments and call index; successful-result records also contain
the result. All registered tools have a log, including tools never called.

Choose specification phases explicitly: before-call conditions see the proposed
attempt, after-call conditions see the actual outcome, and finish conditions gate
completion independently of plan acceptance. Failure to prove a policy is never
reported as success. Specifications omitted from a policy remain uncheckable.
Tool effect groups invalidate dependent observations; unspecified effects are
conservative wildcards. Value equality alone does not establish causal provenance.

`DecisionSpec` describes a plan-owned opaque computation. Pass declared specs to
`parse_plan(..., decisions=...)`, then use `decide("id", ...)`. A host supplies a
`DecisionBinding` through `session.record_decision`; the optional agent uses
`SubmitDecision(action_id, result)`. Types, inputs, and conditions are checked
before the value can advance execution. Invalid outputs have no external effects
and cannot establish plan completion. A decision establishes only its explicitly
validated conditions, not the truth of its accompanying explanation.


A write can invalidate a previously read local even on the planned path. Declare
read/write resource groups accurately and read again before using invalidated
evidence. The verifier models this ordering, including updates on the writing
transition; unrelated resources remain usable. Guidance recipes use the same
freshness resolver as authorization.

For reusable read-only procedures, opt into `Soteria(modular_verification=True)`.
Certificates cover arbitrary inputs satisfying the child precondition; unsupported
composition contexts retain body inlining. Use
`Soteria(reachability_scope="parameterized_inputs")` to require state inhabitation
across valid inputs, or `"concrete_session"` to require it for the current bindings.
A task-specific branch can correctly be absent in the latter scope. See
[verification scope and fallback behavior](semantics.md).

Custom verifier runners must support concurrent calls, or be installed through
`VerificationService(max_workers=1)`. A runner with mutable trusted settings
should implement `cache_key()` returning their immutable JSON-shaped identity.
