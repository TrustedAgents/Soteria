# Quick Reference: Common Mistakes

This is a minimal summary. Detailed guidance is provided when specific errors occur.

| Error | Fix |
|-------|-----|
| **"call not allowed inside invoke halted"** | Move the `call` to a SEPARATE STATE; halted branch can only have `goto` |
| "no success path" | Add at least one path to an accepting state |
| "unreachable state" | Ensure all states connect to terminal states |
| "missing halted branch" | Add `halted => { goto X }` to invoke |
| "guard infeasible" | Remove redundant guards after llm_eval ensures |
| "precondition violation" | Add missing constraints to llm_eval ensures (e.g., `x != ''`) |
| "undefined variable" | Split states — updates are parallel, not sequential |
| "parse error" | Use uppercase AND/OR/NOT, single quotes, `==` for comparison |

## Critical Rules

1. **NO `call` inside invoke branches** — `halted => { goto handle_failure }`, then make the call in `handle_failure { { call X() goto Y } }`
2. **llm_eval ensures must satisfy ALL downstream tool preconditions** — if a tool requires `x != ''`, add it to ensures
3. **seq_contains does NOT imply non-empty** — add explicit `!= ''` check
4. **Updates are parallel** — split states if you need sequential access to `$__result__`
5. **Always handle both `accepted` and `halted` branches** for invoke
6. **Don't add redundant guards** for conditions already guaranteed by llm_eval ensures

## WRONG vs RIGHT: Invoke Halted Pattern

```
# WRONG — call inside halted branch
invoke sub_plan(args) {
    accepted(r) => { goto done }
    halted => { call transfer_to_human_agents('msg') goto error }  # ERROR!
}

# RIGHT — call in separate state
invoke sub_plan(args) {
    accepted(r) => { goto done }
    halted => { goto handle_failure }  # Only goto!
}
handle_failure {
    { call transfer_to_human_agents('msg') goto error }  # Call here!
}
```
