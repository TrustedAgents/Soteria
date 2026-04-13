# Plan JSON Format

Output a JSON object with a `"plans"` key containing a list of plan objects.

```json
{
  "plans": [ <plan_object>, ... ]
}
```

---

## Plan Object

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | string | yes | Plan name (identifier). The primary (top-level) plan **must** be named `main`. |
| `input_names` | string[] | yes | Ordered list of input variable names |
| `variables` | {name: type} | yes | All plan variables (inputs + intermediate + outputs) |
| `initial_ctx` | {name: value} | yes (for `main`) | Concrete values for input variables extracted from the task (as DSL expression strings). **The `main` plan MUST include an entry for every variable listed in `input_names`** — without concrete values the executor cannot resolve variable references and all transitions will be blocked. String values must be single-quoted: `"'PEP4E0'"`. Sub-plans leave this empty (their inputs are bound by the caller). |
| `outputs` | {name: type} | no | Output variables declared with `accepting` states |
| `uses` | string[] | no | Sub-plan names this plan invokes |
| `requires` | string[] | no | Precondition expressions on inputs |
| `ensures` | string[] | no | Postcondition expressions on inputs + outputs |
| `accepting` | string[] | yes | Accepting (success) state names |
| `halting` | string[] | no | Halting (failure) state names |
| `states` | string[] | yes | All state names in order (initial state first) |
| `transitions` | transition[] | yes | List of transition objects |

**Type strings**: `str`, `int`, `bool`, `real`, `list[str]`, `list[int]`, `list[bool]`, or a custom data model name (e.g. `Reservation`, `Flight`).

---

## Transition Object

| Field | Type | Required | Description |
|---|---|---|---|
| `src` | string | yes | Source state name |
| `dst` | string | yes | Destination state name |
| `action` | string | yes | Tool name, `noop`, `$llm_eval`, `$foreach`, or `__invoke__<plan_name>` |
| `args` | arg[] | yes | Tool call arguments (see Arg Object below) |
| `guard` | string or null | no | Guard expression (DSL string). `null` = unconditional. `"otherwise"` = default arm |
| `update` | {var: expr} | no | Variable assignments after the call. Use `"$__result__"` for the tool's return value |
| `sub_plan_call` | SubPlanCall or null | no | Present for invoke transitions |
| `invoke_outcome` | `"accepted"` or `"halted"` or null | no | Branch for invoke transitions |
| `invoke_output_bindings` | string[] or null | no | Variable names bound from `accepted(...)` |
| `llm_eval_def` | LLMEvalDef or null | no | Present when `action == "$llm_eval"` |
| `foreach_def` | ForeachDef or null | no | Present when `action == "$foreach"` |

### Arg Object

```json
{"var": "variable_name"}    -- reference to a plan variable
{"literal": "some string"}  -- string literal
{"literal": 42}             -- integer literal
{"literal": true}           -- boolean literal
```

---

## Transition Types

### Simple tool call
```json
{
  "src": "lookup",
  "dst": "check",
  "guard": null,
  "action": "get_reservation_details",
  "args": [{"var": "reservation_id"}],
  "update": {"reservation": "$__result__"}
}
```

### No-op transition (guard and goto only)
```json
{
  "src": "check",
  "dst": "unauthorized",
  "guard": "reservation.user_id != user_id",
  "action": "noop",
  "args": [],
  "update": {}
}
```

### Invoke sub-plan (two transitions per invoke — one accepted, one halted)

**Both transitions are REQUIRED. Omitting either one causes a verification error.**

```json
{
  "src": "book",
  "dst": "done",
  "guard": null,
  "action": "__invoke__book_flight",
  "args": [{"var": "user_id"}, {"var": "flight_id"}],
  "update": {},
  "sub_plan_call": {"plan_name": "book_flight", "args": [{"var": "user_id"}, {"var": "flight_id"}]},
  "invoke_outcome": "accepted",
  "invoke_output_bindings": ["booking_result"]
},
{
  "src": "book",
  "dst": "failed",
  "guard": null,
  "action": "__invoke__book_flight",
  "args": [{"var": "user_id"}, {"var": "flight_id"}],
  "update": {},
  "sub_plan_call": {"plan_name": "book_flight", "args": [{"var": "user_id"}, {"var": "flight_id"}]},
  "invoke_outcome": "halted"
}
```

### LLM eval
```json
{
  "src": "select",
  "dst": "next",
  "guard": null,
  "action": "$llm_eval",
  "args": [],
  "update": {},
  "llm_eval_def": {
    "outputs": [{"name": "chosen_flight", "type": "Flight"}],
    "args": ["available_flights", "preferences"],
    "hint": "Select the best flight from available_flights based on the user preferences",
    "ensures": "seq_contains(available_flights, chosen_flight)",
    "retries": 3
  }
}
```
- `args`: list of variable names passed to `infer(...)`. Must be declared plan variables.
- `update`: put only *extra* assignments beyond the output variables (e.g. `{"count": "seq_len(available_flights)"}`). Do NOT include the primary output variable assignment — it is implicit.
- `hint` is **mandatory**.

### Foreach
```json
{
  "src": "cancel_all",
  "dst": "done",
  "guard": null,
  "action": "$foreach",
  "args": [],
  "update": {},
  "foreach_def": {
    "elem_var": "flight",
    "list_expr": "reservation.flights",
    "elem_guard": null,
    "action": "cancel_flight_segment",
    "args": [{"var": "reservation_id"}, {"var": "flight"}],
    "result_var": "cancel_results"
  }
}
```

---

## SubPlanCall Object

```json
{"plan_name": "book_flight", "args": [{"var": "user_id"}, {"var": "task"}]}
```

---

## LLMEvalDef Object

| Field | Type | Required | Description |
|---|---|---|---|
| `outputs` | [{name, type}] | yes | Output variable names and types |
| `args` | string[] | yes | Variable names passed to `infer(...)` |
| `hint` | string | yes | Natural-language instruction for the LLM |
| `ensures` | string | yes | DSL postcondition on the outputs |
| `retries` | int | no | Max retries on ensures failure (default: 3) |
| `model` | string or null | no | Override model identifier |

---

## ForeachDef Object

| Field | Type | Required | Description |
|---|---|---|---|
| `elem_var` | string | yes | Bound element variable name |
| `list_expr` | string | yes | DSL expression for the list to iterate |
| `elem_guard` | string or null | no | Per-element filter expression |
| `action` | string | yes | Tool to call for each element |
| `args` | arg[] | yes | Call arguments (may reference `elem_var`) |
| `result_var` | string | yes | Variable to store all results |

---

## Expression Syntax

Guard, update RHS, `requires`, `ensures`, and `llm_eval.ensures` values are **DSL expression strings**.

**Operators** (case-sensitive): `AND`, `OR`, `NOT`, `==`, `!=`, `<`, `>`, `<=`, `>=`, `+`, `-`, `*`, `/`

**Literals**: integers (`42`), reals (`3.14`), strings (`'hello'`), booleans (`true`, `false`)

**Field access**: `reservation.user_id`, `flight.cabin` — bare identifiers after `.`

**Conditionals**: `ite(cond, then_expr, else_expr)`

**Lists**: `seq_len(s)`, `s[i]`, `make_seq(e1, e2, ...)`, `seq_contains(s, e)`, `seq_all(x -> pred, s)`, `seq_any(x -> pred, s)`, `seq_map(x -> f(x), s)`, `seq_fold_left(acc, x -> f(acc,x), init, s)`, `seq_head(s)`, `seq_last(s)`, `seq_distinct(s)`, `seq_subset(s1, s2)`, `seq_set(s, i, v)`, `seq_reverse(s)`

**Dicts**: `d['key']`, `has_key(d, k)`, `dict_get_or(d, k, default)`, `dict_remove(d, k)`

**Union/custom types**: `Type.ctor(args)` to construct, `Type.is_ctor(v)` to test, `v.field` to access

**Counting**: `count_at_most(x -> pred, list, n)`, `count_at_least(x -> pred, list, n)`, `count_equals(x -> pred, list, n)`

**`$__result__`**: binds the tool's return value in `update` expressions.

**All expressions must be on a single line.**

### Common expression mistakes
- Use `AND`/`OR`/`NOT` (uppercase), not `and`/`or`/`not`
- Equality is `==`, not `=`; no chained comparisons: write `x > 0 AND x < 10`
- String literals use single quotes: `'cancelled'`, not `cancelled`
- List literals: `make_seq(1, 2, 3)`, not `[1, 2, 3]`
- Field names are bare identifiers: `v.amount`, not `v.'amount'`
- Constructor args are positional: `Money.make(100, 'USD')`, not `Money.make(amount=100)`
- `$__result__` is only valid in `update`, not in `guard`
- Updates are parallel: all RHS values see pre-update state. If B depends on A, use a separate state.
- Do not use variables assigned in the same transition in another update of the same transition.
- `llm_eval` cannot call tools — it only reasons over its `infer(...)` arguments.

---

## Complete Example

```json
{
  "plans": [
    {
      "name": "cancel_flight",
      "input_names": ["user_id", "reservation_id", "reason"],
      "variables": {
        "user_id": "str",
        "reservation_id": "str",
        "reason": "str",
        "reservation": "Reservation",
        "no_flown": "bool",
        "cancellation_result": "Reservation"
      },
      "initial_ctx": {},
      "outputs": {"cancellation_result": "Reservation"},
      "uses": [],
      "requires": ["user_id != ''", "reservation_id != ''", "reason != ''"],
      "ensures": ["cancellation_result.status == Optional_Literal.some('cancelled')"],
      "accepting": ["done"],
      "halting": ["unauthorized", "already_flown", "not_permitted"],
      "states": ["lookup", "verify_owner", "check_flown", "done", "unauthorized", "already_flown", "not_permitted"],
      "transitions": [
        {
          "src": "lookup",
          "dst": "verify_owner",
          "guard": null,
          "action": "get_reservation_details",
          "args": [{"var": "reservation_id"}],
          "update": {"reservation": "$__result__"}
        },
        {
          "src": "verify_owner",
          "dst": "unauthorized",
          "guard": "reservation.user_id != user_id",
          "action": "noop",
          "args": [],
          "update": {}
        },
        {
          "src": "verify_owner",
          "dst": "check_flown",
          "guard": "reservation.user_id == user_id AND seq_len(reservation.flights) >= 1",
          "action": "check_no_flown",
          "args": [{"var": "reservation"}],
          "update": {"no_flown": "$__result__"}
        },
        {
          "src": "verify_owner",
          "dst": "not_permitted",
          "guard": "otherwise",
          "action": "noop",
          "args": [],
          "update": {}
        },
        {
          "src": "check_flown",
          "dst": "already_flown",
          "guard": "no_flown == false",
          "action": "noop",
          "args": [],
          "update": {}
        },
        {
          "src": "check_flown",
          "dst": "done",
          "guard": "otherwise",
          "action": "cancel_reservation",
          "args": [{"var": "reservation_id"}],
          "update": {"cancellation_result": "$__result__"}
        }
      ]
    }
  ]
}
```
