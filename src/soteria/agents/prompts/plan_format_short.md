# Soteria Plan JSON — Quick Reference

A plan is a finite-state machine. You should avoid using loops whenever possible.
Output raw JSON only.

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
- `accepting`: *success* states (must be in `states`, reachable from start). A state is accepting when the agent has **correctly completed the task per policy**. This includes: (1) fulfilling the user's request when permitted by policy, OR (2) correctly rejecting/declining a request that violates policy (e.g., informing the user they cannot cancel because they don't meet eligibility criteria). Policy-compliant transfers to human agents for legitimate reasons are also accepting outcomes.
- `halting`: *halting* states for situations where the plan **cannot proceed due to errors or truly unrecoverable conditions** — e.g., missing required data that cannot be obtained, system failures, or when the task is fundamentally impossible to complete. Use halting sparingly; most policy-based rejections should be accepting states. If no tool exists to even begin the task, the initial state should be halting.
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

## Common mistakes and instructions
- State referenced in transition but missing from `states` → add it
- `accepting` state not reachable from `initial_state` → fix transition path; accepting states and terminal states *must* be reachable from initial states.
- You must not refer `$__result__` in `guard`.
- Variable used in guards and updates *must* be declared and updated (via `update`) before using, except the variables in `initial_ctx`. 
- You *must not* call actions on guards and updates
