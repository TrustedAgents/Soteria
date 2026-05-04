# Policy Violation Fixes

## What went wrong
The verifier proved your plan can reach a state that violates a safety/policy rule.
The error message names the violated spec and the transition that reaches it.

## Fix patterns

1. **Guard before the restricted action** — add an explicit guard that blocks the
   transition when the policy condition is unmet, routing to `halting(error)` or
   `transfer_to_human` instead.

2. **Invoke the right sub-plan** — many policy checks are encoded in pre-verified
   sub-plans. If a sub-plan exists for the operation, invoke it. It already
   enforces the policy internally via its `requires` preconditions and internal guards.

3. **Read the spec name** — the spec label in the error tells you exactly which
   policy clause was violated. Map it to the rule in the policy section of your
   system prompt, then add the missing precondition check.

4. **Handle `halted()` branches** — a `halted()` result from `invoke()` means the
   sub-plan rejected the request on policy grounds. You must handle this case
   explicitly (e.g. by routing to `transfer_to_human` or a halting state).

## Common causes
- Performing an action without first verifying user eligibility
- Missing `halted()` branch after `invoke()` — halted means policy blocked it
- Hardcoding an outcome instead of checking it from tool results
- Skipping a required eligibility check that a sub-plan enforces via `requires`
