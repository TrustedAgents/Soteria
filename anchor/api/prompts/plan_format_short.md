# Anchor Plan JSON — Quick Reference

A plan is a finite-state machine. Output raw JSON only.

## Schema
```json
{
  "states":            ["s0", "s1", "done"],
  "initial_state":     "s0",
  "accepting":         ["done"],
  "halting:"           ["terminated"],
  "variables":         {"balance": "int", "user": "string"},
  "initial_ctx":       {"balance": 100, "user": "'username1'"},
  "transitions":       [ ... ]
}
```
- `states`: all labels (must include every state used in transitions)
- `initial_state`: start state (must be in `states`)
- `accepting`: *success* states (must be in `states`, reachable from start); success means that the requested actions are performed. You should not put a state in `accepting` if not all actions requested by the user is performed before reaching accepting state.
- `halting`: *halting* states, which may due to operations that cannot be handled further (e.g., control transferred to human). Importantly, if there is no tool that can complete the task, the initial state should be a `halting` state.
- `variables`: every variable used in guards/updates/constraints
- `initial_ctx`: variables and its values available at initial state (inputs to the plan). It *must only* include user-provided inputs.

## Variable types
`int`, `real`/`float`, `bool`, `string`/`str`, etc., and pydantic data models (concrete values should be represented as valid json objects).
Please refer to the plan-specific instructions for more detail.

## Transition object
```json
{
  "src":    "s0",
  "dst":    "s1",
  "action": "transfer",
  "args":   [{"var": "balance"}, {"literal": "100"}],
  "guard":  "approved == true",
  "update": {"balance": "$__result__"}
}
```
- `src`/`dst`: state labels (required)
- `action`: tool name (required)
- `args`: positional args — `{"var": "x"}` passes current value of plan variable `x`. This *must only* be used for a single variable (no expressions over variables); `{"literal": v}` passes constant `v` or expressions with variables and/or constants (e.g., `"balance * 2"`). String literals **must** begin and end with a single quote (`'`). For example `user: "'username1'"`; numerical values should also be in a string, which will be parsed (e.g., "100", "42.42").  
- `guard`: DSL boolean — omit for unconditional transition: guard must only be defined over **available variables** at current state.
- `update`: maps variable names to DSL expressions computed after action; use `"$__result__"` to capture return value. Note that this is a *parallel update*. For instance `update: {"x": "$__result__", "y": "x"}` will update `x` to `$__result__` and `y` to the *old* value of `x`.

## Complete example
```json
{
  "states": ["idle", "done"],
  "initial_state": "idle",
  "accepting": ["done"],
  "variables": {"balance": "int", "amount": "int", "user": "string", "some_list_of_ints": "list[int]"},
  "initial_ctx": {
    "balance": 100,
    "amount": 50,
    "user": "'username1'",
    "some_list_of_ints": "make_seq(1, 2, 3)"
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
- Variable used in guard/update but not initialized → include in an `update` before using the variable; treat this as a program.
