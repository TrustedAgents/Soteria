# Anchor Plan JSON — Quick Reference

A plan is a finite-state machine. Output raw JSON only.

## Schema
```json
{
  "states":            ["s0", "s1", "done"],
  "initial_state":     "s0",
  "accepting":         ["done"],
  "variables":         {"balance": "int", "user": "string"},
  "initial_ctx":       {"balance": 100, "user": "'username1'"},
  "transitions":       [ ... ]
}
```
- `states`: all labels (must include every state used in transitions)
- `initial_state`: start state (must be in `states`)
- `accepting`: terminal states (must be in `states`, reachable from start)
- `variables`: every variable used in guards/updates/constraints
- `initial_ctx`: variables and its values available at initial state (inputs to the plan)

## Variable types
`int`, `real`/`float`, `bool`, `string`/`str`,
`array_int`, `array_real`, `array_bool`, `array_string`,
`dict_int`, `dict_real`, `dict_bool`, `dict_string`, and pydantic data models (concrete values should be represented as valid json objects).

## Transition object
```json
{
  "src":    "s0",
  "dst":    "s1",
  "action": "transfer",
  "args":   [{"var": "balance"}, {"literal": 100}],
  "guard":  "approved == true",
  "llm_extract": { ... }
  "update": {"balance": "$__result__"}
}
```
- `src`/`dst`: state labels (required)
- `action`: tool name (required)
- `args`: positional args — `{"var": "x"}` passes current value of plan variable `x`. This *must only* be used for a single variable (no expressions over variables); `{"literal": v}` passes constant `v` or expressions with variables and/or constants (e.g., `"balance * 2"`). String literals **must** begin and end with a single quote (`'`). For example `user: "'username1'"`.  
- `guard`: DSL boolean — omit for unconditional transition: guard must only be defined over **available variables** at current state.
- `update`: maps variable names to DSL expressions computed after action; use `"$__result__"` to capture return value. Note that this is a *parallel update*. For instance `update: {"x": "$__result__", "y": "x"}` will update `x` to `$__result__` and `y` to the *old* value of `x`.

### llm_extract
The schema of an LLM-extract directive is the following
```json
{
  "<variable name>": {"type": "<type>", "guarantee": "<boolean expr over variable name>"} 
  ...
}
```
- `<variable name>` is the name of output variable as part of results from LLM-based information extraction
- `type` is the type of the variable; this must be chosen from available types
- `guarantee` is a boolean formula over expressions with the variable name, denoting the constraints on the value for the variable; `true` if unrestricted. This *must not* involve calls to any other actions, only primitive operations (e.g., addition, map, filter, etc) are allowed.
It can involve variables available at the current state (before transition). Any reference to the variable will be resolved to the value *prior* to  performing the assignments in the `update` field.

## Complete example
```json
{
  "states": ["idle", "done"],
  "initial_state": "idle",
  "accepting": ["done"],
  "variables": {"balance": "int", "amount": "int", "user": "string"},
  "initial_ctx": {
    "balance": 100,
    "amount": 50,
    "user": "'username1'"
  },
  "transitions": [{
    "src": "idle", "dst": "done",
    "action": "charge",
    "args": [{"var": "amount"}],
    "guard": "balance >= amount",
    "llm_extract": {
      "llm_computed_no_tool": {"type": "int", "guarantee": "llm_computed_no_tool == balance - amount"}
    }
    "update": {"balance": "balance - amount"}
  }]
}
```

## Common mistakes
- State referenced in transition but missing from `states` → add it
- `accepting` state not reachable from `initial_state` → fix transition path
- Refering `$__result__` in `guard`; this is not allowed.
- `"$__result__"` in `update` but no contract registered for that action → add contract
- Action used in transition not registered as a tool → register it first
- Variable used in guard/update but not declared in `variables` → declare it
