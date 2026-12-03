# Writing an application

An application declares tools, plans, policies and task types as separate
components. `examples/batch_audit/` keeps each in its own module and is a good
template; the snippets below come from it.

## Types

Types are `Primitive.INT`, `BOOL`, `STRING`, `UNIT`, `SequenceType(element)` and
`RecordType(((name, type), ...))`. Records have exactly their declared fields.
Custom structural types used in schemas are registered by the component that
introduces them as `TypeDefinition(name, type)`.

```python
ITEM = RecordType((("id", Primitive.STRING), ("text", Primitive.STRING)))
TypeDefinition("audit.item", ITEM)
```

There are no floats; represent amounts as integers, such as cents.

## Tools

```python
INPUT = RecordType((("item", ITEM), ("occurrence", Primitive.INT)))
REPORT = RecordType((("approved", Primitive.BOOL), ("item_id", Primitive.STRING)))
INSPECT = ToolDefinition(
    "audit.inspect",
    INPUT,
    REPORT,
    ToolContract(
        requires=parse_expression("args.occurrence >= 0", {"args": INPUT}),
        ensures=parse_expression("result.item_id == args.item.id",
                                 {"args": INPUT, "result": REPORT}),
    ),
    Effects(reads=(), writes=()),
    "Inspect one selected document occurrence",
)

class AuditTools:
    namespace, version = "audit.tools", "1"
    types = (TypeDefinition("audit.item", ITEM),)
    tools = (INSPECT,)
```

- **Contracts** use `args`, and in `ensures` also `result`. Both must be boolean.
  A contract is an assumption in the static proof and is checked again at
  runtime: a `requires` failure refuses the call, an `ensures` failure is a
  recorded breach.
- **Effects** name the resource groups a tool reads and writes. The default is
  `("*",)` for both: unknown, so it conflicts with everything. Declare `()` only
  for a tool that really reads or writes nothing. A write invalidates earlier
  observations of every group it writes, so a plan must read again before it uses
  them (see [freshness](semantics.md#freshness)).
- **Descriptions** are shown to planners; they never change what is enforced.

## Plans in restricted Python

`parse_plan` turns the source of one function into an immutable
`PlanDefinition`. It parses the syntax tree directly and never imports or runs the
function.

```python
ITEM_PLAN = parse_plan(
    """def inspect(item: Item, occurrence: int) -> bool:
    report = tool("audit.inspect", item=item, occurrence=occurrence)
    if report.approved:
        return True
    else:
        halt()
""",
    plan_id="audit.one",
    tools={INSPECT.id: INSPECT},
    types={"Item": ITEM},
    filename="audit_one.py",
).plan
```

`parse_plan(source, *, plan_id, tools, plans, decisions, types, contract,
filename)` returns `ParsedPlan(plan, source_map)`. Errors (`PlanSyntaxError`)
carry line and column. Source positions survive into verification reports, so a
failed obligation points back to the plan line.

**Inputs** need annotations: `int`, `bool`, `str`, `None`, `list[T]`, or a name
from `types`. Inputs cannot be reassigned. Result types of tools, sub-plans and
decisions are inferred; an empty list literal needs an annotation.

**Statements**: assignment to locals, `if`/`elif`/`else`, `return`, `assert`,
`pass`, `halt()`, and actions:

| Action | Meaning |
| --- | --- |
| `tool("id", name=value, ...)` | call a tool; also accepts one positional argument record |
| `invoke("plan_id", ...)` | call a registered sub-plan |
| `decide("id", ...)` | ask for an explicit typed decision (see [decisions](#decisions)) |
| `foreach("plan_id", xs, args={...}, max_items=N)` | call a sub-plan for each element, in order |

In `foreach`, `item` and `index` are bound inside `args` (rename them with
constant `item=` and `index=` options). Duplicate elements keep distinct indices.
A collection longer than `max_items` is an integrity failure before any iteration.

**Ordered and nondeterministic branches.** An ordinary `if` keeps Python's order:
the first true guard wins. Explicit nondeterminism is written:

```python
with choose():
    with option(contact.email != ""):
        tool("contact.email", address=contact.email, message=message)
    with option(contact.phone != ""):
        tool("contact.sms", address=contact.phone, message=message)
```

Every enabled option stays possible until an actual call tells them apart. The
proof covers all of them.

**`halt()`** is a refusal to proceed. It is never task completion. **`assert`** is
an integrity check: a failing assert is an integrity error, and an enabled error
path prevents a verified proof.

**Expressions**: typed constants, records, finite lists, field access, indexing,
integer `+ - *`, comparisons, `and or not`, `len`, `singleton`, `concat`, and
finite `all(p for x in xs)` / `any(...)`. Not supported: floats, negative
indexing, arbitrary calls, imports, loops, other comprehensions, exceptions,
default arguments, decorators. Evaluation is strict: an invalid index is an error
even behind `False and ...` (see [expressions](semantics.md#expressions)).

## Contracts on plans

`PlanContract(requires, ensures, effect)` over `args` (and `result` in `ensures`
and `effect`). State a sub-plan's input requirements as `requires`, not as an
`assert` in the body; a body assert prevents certification.

## Policies

A policy formula ranges over the trace of the session:

- `task`: the typed task context;
- `attempts["tool.id"]`: every attempted call of that tool, each with `args` and
  an integer `index`;
- `results["tool.id"]`: every successful call, with `args`, `index` and `result`.

Every registered tool has both logs from the start, empty if never called. Build
the schema with `trace_schema(tools, context_type)`:

```python
SCHEMA = trace_schema({INSPECT.id: INSPECT}, CONTEXT)
INPUT_RULE = parse_expression(
    'all(0 <= c.args.occurrence < len(task.items) '
    'and c.args.item == task.items[c.args.occurrence] for c in attempts["audit.inspect"])',
    SCHEMA,
)

class AuditPolicies:
    namespace, version, types = "audit.policies", "1", ()
    policies = (
        Policy(
            "audit.scope",
            "Inspect only the document at its selected occurrence",
            (Specification("audit.scope.spec", INPUT_RULE,
                           (CheckPhase.BEFORE_CALL, CheckPhase.AFTER_CALL)),),
            ("audit.batch",),          # task types; empty means application-wide
        ),
    )
```

Choose the phases deliberately:

- `BEFORE_CALL` sees the proposed attempt and can refuse it;
- `AFTER_CALL` sees the actual outcome;
- `FINISH` gates completion, independently of whether the plan was accepted.

A formula is re-evaluated at every phase it lists. A policy with a rule but no
specification is recorded as uncheckable, never as satisfied. Specifications can
also require argument provenance (`argument_sources`, see
[evidence](evidence.md)).

## Task types

```python
TASK = TaskType(
    "audit.batch",
    required_policy_sets=("audit.policies",),
    relevant_plans=("audit.all",),
    context=CONTEXT,
)
```

A task must list every policy set that contains a policy applicable to it;
application-wide policies always apply. `relevant_plans` selects what planners
are shown.

## Decisions

A `DecisionSpec(id, parameters, result, contract, description)` declares an opaque
computation owned by the plan, such as a judgment a model makes. Pass specs to
`parse_plan(..., decisions=...)` and use `decide("id", ...)`. At runtime the host
submits a `DecisionBinding` through `session.record_decision`. Its type, inputs
and contract are checked before the value can advance the plan. A decision
establishes only its declared conditions; any explanation that accompanies it is
not evidence. The proof quantifies over every value the contract allows.

## Sub-plans and certificates

Sub-plans are verified compositionally by default. Each library plan is certified
once per task: its body is proved for all inputs satisfying its `requires`, against
every policy of the task. A parent then uses the certificate at each call site
instead of the body. `engine.prepare(task_type, context)` certifies a task's library
ahead of the first session and returns which plans were certified.

A parent sees a certified child's calls only through the certificate. When a parent
must rely on what the child did, declare an *effect clause* over the rows the
invocation appends, `added.attempts["tool"]` and `added.results["tool"]`:

```python
plan = parse_plan(source, plan_id="app.verify", tools=tools).plan
effect = parse_expression(
    'not result or any(c.result for c in added.results["app.check"])',
    effect_schema(tools, plan.parameters, plan.result),
)
plan = replace(plan, contract=replace(plan.contract, effect=effect))
```

An effect clause may compare the indices of those rows with each other, not with
constants. A child that cannot be certified (it uses opaque decisions, its proof
fails or times out, or the task has a value-flow policy or a call-boundary policy
that is not prefix-closed) is inlined into its callers instead.
`Soteria(modular_verification=False)` inlines everywhere;
`Soteria(trace_contracts=False)` hides a child's calls from the parent's proof and
leaves policies across the call to the runtime monitor.

## Checklist for a new application

1. Declare types and tools with accurate effects and contracts.
2. Write each policy rule in prose, then as one or more specifications with
   explicit phases. Test each against traces that should pass and fail.
3. Write plans; register reusable ones in a library with contracts.
4. Declare task types that list their policy sets and relevant plans.
5. Call `engine.prepare(task)` and check that the library certifies.
6. Write tests for refused calls and blocked completion, not only the happy path.
