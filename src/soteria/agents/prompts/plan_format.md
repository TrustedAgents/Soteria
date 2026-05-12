# Soteria Plan JSON Format

A plan is a finite-state machine over typed variables. Each state is a node; each
transition is a guarded, labelled edge that fires an action and optionally updates
the variable store. Submit a plan via the `submit_plan` tool.

---

## Top-level object

```json
{
  "states":            ["s0", "s1", "done"],
  "initial_state":     "s0",
  "accepting":         ["done"],
  "variables":         { "balance": "int", "user": "string" },
  "input_constraints": { "balance": "balance > 0" },
  "transitions": [ ... ]
}
```

| Field               | Required | Type              | Description |
| ------------------- | -------- | ----------------- | ----------- |
| `states`            | **yes**  | `list[string]`    | All state labels. Must include `initial_state` and every state referenced in transitions. Make these names self-explanatory. |
| `initial_state`     | **yes**  | `string`          | Label of the unique start state. Must appear in `states`. |
| `accepting`         | **yes**  | `list[string]`    | One or more terminal states. Execution succeeds when the plan reaches one of these. Must be a subset of `states`. |
| `variables`         | **yes**  | `dict[str → type]`| Declares every symbolic variable used in guards, updates, and input constraints. See [Types](#types) below. |
| `input_constraints` | no       | `dict[str → expr]`| One DSL constraint per variable that restricts the domain of initial inputs. Omit to leave the variable unconstrained. |
| `transitions`       | **yes**  | `list[Transition]`| Ordered list of transition objects. See [Transition object](#transition-object) below. |

---

## Types

The type string for each variable must be one of:

| Type string     | Meaning                                    |
| --------------- | ------------------------------------------ |
| `int`           | Arbitrary-precision integer                |
| `real` / `float`| Real (rational) number                    |
| `bool`          | Boolean                                    |
| `string` / `str`| Symbolic string                           |
| `array_int`     | Int-indexed array of integers              |
| `array_real`    | Int-indexed array of reals                 |
| `array_bool`    | Int-indexed array of booleans              |
| `array_string`  | Int-indexed array of strings               |
| `dict_int`      | String-keyed dictionary of integers        |
| `dict_real`     | String-keyed dictionary of reals           |
| `dict_bool`     | String-keyed dictionary of booleans        |
| `dict_string`   | String-keyed dictionary of strings         |

---

## Transition object

Each element of `transitions` must have:

```json
{
  "src":    "s0",
  "dst":    "s1",
  "action": "transfer",
  "args":   [{"var": "balance"}, {"literal": 100}],
  "guard":  "balance >= 100",
  "update": {"balance": "$__result__"}
}
```

| Field    | Required | Type              | Description |
| -------- | -------- | ----------------- | ----------- |
| `src`    | **yes**  | `string`          | Source state label. Must appear in `states`. |
| `dst`    | **yes**  | `string`          | Destination state label. Must appear in `states`. |
| `action` | **yes**  | `string`          | Name of the tool to invoke. Must match a registered tool name. |
| `args`   | no       | `list[Arg]`       | Arguments passed to the action at runtime. Defaults to `[]`. See [Args](#args). |
| `guard`  | no       | `string` (DSL)    | Boolean DSL expression that must hold for the transition to fire. Defaults to `true`. See [expr_syntax.md](expr_syntax.md). |
| `update` | no       | `dict[str → expr]`| Specifies how the variable store changes after the action executes. Omit if the action has no side effects on plan variables. See [Update](#update). |

### Args

Each element of `args` is an object with exactly one of two keys:

| Form                        | Meaning |
| --------------------------- | ------- |
| `{"var": "balance"}`        | Pass the current value of the plan variable `balance` as this argument. |
| `{"literal": 42}`           | Pass the literal value `42` (int, float, bool, or string) as this argument. |

Arguments are passed positionally to the action's callable in the order listed.

**Examples:**

```json
"args": [{"var": "query"}, {"literal": 10}, {"literal": "desc"}]
```

```json
"args": []
```

### Guard

A DSL boolean expression over plan variables. The transition can only fire if the
guard evaluates to `true` in the current variable store. If omitted the transition
is unconditionally enabled.

**Examples:**

```json
"guard": "balance >= amount"
"guard": "retries < 3 AND status == 'pending'"
"guard": "NOT done"
```

See [expr_syntax.md](expr_syntax.md) for the full grammar and operator list.

### Update

A mapping from variable names to DSL expressions that compute new variable values
*after* the action has successfully executed.

| Value       | Meaning |
| ----------- | ------- |
| `"$__result__"` | Use the return value of the action callable as the new value. The action must have a registered contract with a matching `result_type`. |
| Any DSL expression | Evaluate the expression in the current (pre-action) variable store and assign the result. |

**Rules:**
- Only variables declared in `variables` may appear as keys.
- If an action returns a meaningful value that the plan depends on, you **must** include an update entry whose value is `"$__result__"`, otherwise the result is discarded.
- Variables not listed in `update` retain their current values.

**Examples:**

```json
"update": {"balance": "$__result__"}
"update": {"retries": "retries + 1", "last_error": "'timeout'"}
"update": {}
```

---

## input_constraints

Restricts the symbolic initial values of variables. Each key is a variable name
from `variables`; each value is a DSL boolean expression referencing only that
variable (or other declared variables).

```json
"input_constraints": {
  "balance": "balance > 0",
  "limit":   "limit >= 10 AND limit <= 1000"
}
```

Omit a variable to leave it unconstrained (it ranges over the full type domain).

---

## Minimal complete example

A two-state plan that calls `charge(amount)`, updating `balance` with the result,
and terminates when the balance reaches zero.

```json
{
  "states": ["idle", "done"],
  "initial_state": "idle",
  "accepting": ["done"],
  "variables": {
    "balance": "int",
    "amount":  "int"
  },
  "input_constraints": {
    "balance": "balance > 0",
    "amount":  "amount > 0 AND amount <= balance"
  },
  "transitions": [
    {
      "src":    "idle",
      "dst":    "done",
      "action": "charge",
      "args":   [{"var": "amount"}],
      "guard":  "balance >= amount",
      "update": {"balance": "balance - amount"}
    }
  ]
}
```

---

## Common mistakes

| Mistake | Fix |
| ------- | --- |
| A state referenced in a transition is not listed in `states` | Add it to `states`. |
| `initial_state` is not in `states` | Add the initial state to `states`. |
| `accepting` contains a state with no incoming path from `initial_state` | Ensure at least one transition sequence leads to each accepting state. |
| An `update` key references an undeclared variable | Declare the variable in `variables`. |
| `"$__result__"` in `update` but no contract is registered for the action | Register a contract via `register_tool` or `submit_contracts` first. |
| A transition fires an unregistered action | Register all actions with `register_tool` before submitting the plan. |
