# Anchor Plan JSON — Quick Reference

A plan is a finite-state machine. Output raw JSON only.

## Schema
```json
{
  "states":            ["s0", "s1", "done"],
  "initial_state":     "s0",
  "accepting":         ["done"],
  "variables":         {"balance": "int", "user": "string"},
  "input_constraints": {"balance": "balance > 0"},
  "transitions":       [ ... ]
}
```
- `states`: all labels (must include every state used in transitions)
- `initial_state`: start state (must be in `states`)
- `accepting`: terminal states (must be in `states`, reachable from start)
- `variables`: every variable used in guards/updates/constraints
- `input_constraints`: optional DSL constraint per variable on initial value

## Variable types
`int`, `real`/`float`, `bool`, `string`/`str`,
`array_int`, `array_real`, `array_bool`, `array_string`,
`dict_int`, `dict_real`, `dict_bool`, `dict_string`, and pydantic data models.

## Transition object
```json
{
  "src":    "s0",
  "dst":    "s1",
  "action": "transfer",
  "args":   [{"var": "balance"}, {"literal": 100}],
  "guard":  "approved == true",
  "update": {"balance": "$__result__"}
}
```
- `src`/`dst`: state labels (required)
- `action`: tool name (required)
- `args`: positional args — `{"var": "x"}` passes current value of plan variable `x`; `{"literal": v}` passes constant `v`
- `guard`: DSL boolean — omit for unconditional transition: guard must only be defined over **available variables** at current state.
- `update`: maps variable names to DSL expressions computed after action; use `"$__result__"` to capture return value

## Complete example
```json
{
  "states": ["idle", "done"],
  "initial_state": "idle",
  "accepting": ["done"],
  "variables": {"balance": "int", "amount": "int"},
  "input_constraints": {
    "balance": "balance > 0",
    "amount": "amount > 0 AND amount <= balance"
  },
  "transitions": [{
    "src": "idle", "dst": "done",
    "action": "charge",
    "args": [{"var": "amount"}],
    "guard": "balance >= amount",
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
