# Soteria — Improvement Roadmap

## 1. Tool Specifications

### 1.1 Contract inference from tool implementations
Many tool functions have obvious contracts derivable from their code — null checks, range constraints, return type guarantees. A static analysis pass (or LLM-assisted pass) over tool source code could generate candidate `pre`/`post` strings, presented to the developer for approval.

### 1.2 Graduated contract strength
Instead of all-or-nothing contracts, support `weak`/`strong` tiers. A weak contract captures type constraints and nullability (`reservation_id != ''`). A strong contract captures semantic guarantees (`$__result__.status == 'cancelled'`). The verifier could warn when only weak contracts are available for safety-critical tools.

### 1.3 Runtime contract learning
After executing many tasks, mine the traces for empirical invariants (e.g., "get_reservation_details always returns a result where `.user_id` matches the input `user_id`"). These become candidate postconditions. Daikon-style invariant detection applied to tool contracts.

### 1.4 Relational contracts across tools
Currently each tool's contract is independent. Many properties are inter-tool: "the reservation returned by `get_reservation_details` is the same object mutated by `cancel_reservation`." A lightweight relational contract layer — even just equality constraints on shared identifiers — would strengthen the provenance graph significantly.

## 2. Domain Policy

### 2.1 Semi-automated spec synthesis from policy
Structure the policy document with formal anchors — tagged clauses like `[SPEC:cancel_requires_lookup] Before cancelling, the agent must verify the reservation exists.` An LLM pass translates each tagged clause into a candidate `Spec` using the available primitives (`ForAll`, `happens_before`, `formula`, etc.), which a developer reviews.

### 2.2 Policy decomposition into checkable layers
Separate the policy into:
- **Structural rules** (tool ordering, required lookups) → `HappensBefore` / `ValueFlows` specs
- **Data constraints** (balance checks, eligibility) → `Constraint` / `formula` specs
- **Judgment calls** (customer satisfaction, exception handling) → not formalizable, stay as LLM prompt guidance

### 2.3 Policy coverage reporting
Track which policy clauses are covered by formal specs and which aren't. A coverage report ("12 of 18 cancellation policy rules have formal specs") makes the gap visible and prioritizable.

### 2.4 Domain-specific spec templates
For common patterns (CRUD workflows, approval chains, balance invariants), provide parameterized spec templates: `authorization_before_mutation(auth_tool, mutation_tool, id_field)` that generates the `ForAll/Exists/HappensBefore/formula` boilerplate.

## 3. Plan Generation

### 3.1 Hierarchical plan generation
Currently the planner generates the entire plan at once. For complex tasks, generate a skeleton first (states + transitions without guard expressions), verify the structure, then fill in guards and updates in a second pass. Each pass is a simpler LLM task with tighter constraints.

### 3.2 Expression-level feedback
When a guard fails to parse or a precondition is infeasible, pinpoint the specific sub-expression that fails, show what the solver found as a counterexample, and suggest a concrete fix pattern. Extend the `_check_llm_eval_ensures` diagnostic approach to all verification stages.

### 3.3 Plan repair instead of regeneration
When verification fails on retry, the planner regenerates the entire plan. For localized failures (one infeasible guard, one missing tool call), a targeted repair pass — "change only the transition from state X to state Y" — would be faster and more reliable. The verifier already identifies which state/transition failed; use that to scope the repair.

### 3.4 Few-shot plan examples per domain
The planner prompt includes the DSL syntax reference but no domain-specific examples. Including 2-3 verified plans from the same domain would dramatically improve first-attempt success rates. The `PlanRegistry` already stores verified sub-plans — their DSL source could be included as examples.

### 3.5 Constrained decoding for DSL structure
The outer structure of a plan (state names, `goto` targets, `call` action names) comes from a finite vocabulary. Using structured generation or grammar-constrained decoding for these tokens while leaving guard expressions free-form would eliminate an entire class of syntax errors.

### 3.6 Separate planning and expression writing models
Use a stronger/more expensive model for the high-level plan structure (which states, which tools, what ordering) and a cheaper model for filling in individual guard expressions (which are more mechanical).

## 4. Runtime Performance

### 4.1 Proactive state guidance
Translate Z3 guards into natural language hints in the executor prompt. Instead of just showing available actions, explain what each guard requires in plain English, reducing the LLM's need to reason about symbolic expressions.

### 4.2 Adaptive tool call inference
Extend `_infer_from_unique_action`: when multiple transitions match the action but with different guards, evaluate which guard is satisfiable given the current concrete state and auto-select.

### 4.3 Speculative execution for READ tools
For READ-only tools, execute speculatively before the LLM proposes them — if the plan has a single outgoing READ transition with a satisfiable guard, fire it immediately. Saves an LLM round-trip. Reuse the `mutates_state` classification from TimeTravel.

### 4.4 Compilation caching
Cache compiled plans by their DSL source hash. When the same sub-plan structure recurs across tasks, skip recompilation entirely.

### 4.5 Parallel sub-plan execution
When the provenance graph shows no data dependency between two sub-plan invocations, execute them in parallel.

### 4.6 Better TimeTravel target selection
Use value-flow analysis to automatically identify the earliest safe state that avoids the failing path, instead of asking the LLM to pick from a list.

## 5. Cross-Cutting

### 5.1 Spec difficulty estimation
Before verification, estimate whether a spec is likely to be hard for the solver. Route hard specs to longer solver timeouts and easy specs to fast paths.

### 5.2 Incremental verification
When a plan is repaired (one transition changed), re-verify only the affected states and specs rather than re-running the full pipeline.

### 5.3 Multi-model benchmarking infrastructure
Run the same task set with different models for planner vs executor, track per-model metrics (first-attempt pass rate, average retries, runtime steps, spec violations).

### 5.4 Spec violation root-cause analysis
When a runtime trace violates a spec, trace back through the provenance chain to identify which specific tool call or LLM decision caused the violation.

## Priority

Highest-impact improvements:
1. **Semi-automated spec synthesis from policy** (2.1) — scales to new domains
2. **Plan repair instead of regeneration** (3.3) — improves retry success rate
3. **Proactive state guidance** (4.1) — reduces runtime steps
