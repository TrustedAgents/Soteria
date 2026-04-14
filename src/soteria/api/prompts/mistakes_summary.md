# Quick Reference: Common Mistakes

This is a minimal summary. Detailed guidance is provided when specific errors occur.

| Error | Fix |
|-------|-----|
| "no success path" | Add at least one path to an accepting state |
| "unreachable state" | Ensure all states connect to terminal states |
| "missing halted branch" | Add `halted => { goto X }` to invoke |
| "guard infeasible" | Remove redundant guards after llm_eval ensures |
| "precondition violation" | Add missing constraints to llm_eval ensures (e.g., `x != ''`) |
| "undefined variable" | Split states — updates are parallel, not sequential |
| "parse error" | Use uppercase AND/OR/NOT, single quotes, `==` for comparison |

## Critical Rules

1. **llm_eval ensures must satisfy ALL downstream tool preconditions** — if a tool requires `x != ''`, add it to ensures
2. **seq_contains does NOT imply non-empty** — add explicit `!= ''` check
3. **Updates are parallel** — split states if you need sequential access to `$__result__`
4. **Always handle both `accepted` and `halted` branches** for invoke
5. **Don't add redundant guards** for conditions already guaranteed by llm_eval ensures
