## Common Mistakes and Fixes

| # | Mistake | Fix |
|---|---------|-----|
| 1 | State used in `goto` but never declared as a block or terminal | Add a state block or `accepting`/`halting` declaration for that label |
| 2 | `accepting` or `halting` state is not reachable from the initial state | Fix transitions so every terminal state has a path from the initial state |
| 3 | `$__result__` referenced in a guard | Guards execute *before* the call — move result-dependent logic into a subsequent state with the result stored in a `vars` variable |
| 4 | Variable used in a guard or update before being declared or initialized | Declare it in `vars`; ensure it is assigned (via an update) in a transition that executes before the state that reads it |
| 5 | String literal missing single quotes — e.g., `user = alice` | Write `user = 'alice'`; bare identifiers are treated as variable references |
| 6 | Tool call embedded inside a guard or update expression — e.g., `guard: get_status(x) == 'ok'` | Only `call` statements in transition bodies are allowed; guards and updates must be pure expressions |
| 7 | Expecting sequential update semantics — e.g., `x = $__result__` then `y = x` expecting `y` to get the new `x` | Updates are **parallel**: all RHS expressions evaluate using pre-update values. If you need `y` to see the new `x`, use a second state |
| 8 | Marking a state `accepting` before all requested actions are complete | Only reach an `accepting` state after every required tool call has been made |
| 9 | Putting computed/derived values in `inputs` | Only user-provided inputs belong in `inputs`; move computed variables to `vars` with no initial value |
| 10 | Adding an unnecessary loop for a task that is inherently linear | Model as a straight chain of states; only use back-edges when the task genuinely requires iteration |
| 11 | Guard conditions across arms of the same state are not exhaustive or overlap | Guards in the same state should be mutually exclusive and cover all relevant cases; missing branches leave the FSM stuck |
| 12 | Using lowercase `and`/`or`/`not` in expressions | Boolean keywords are uppercase: `AND`, `OR`, `NOT` |
| 13 | Using `=` for equality check — e.g., `status = 'ok'` | Use `==` for equality; `=` is only valid in update assignments |
| 14 | Chained comparisons — e.g., `0 < x < 10` | Write `x > 0 AND x < 10`; chained comparisons are not supported |
| 15 | Using `[1, 2, 3]` as a sequence literal | Use `make_seq(1, 2, 3)`; bracket literals are not valid |
| 16 | Confusing `s[i]` (returns `T`) with `seq_at(s, i)` (returns `Seq[T]`) | Use `s[i]` to get element `T`; use `seq_at` only when a sub-sequence is needed |
| 17 | Quoted field name after dot — e.g., `v.'amount'` | Field names must be bare identifiers: `v.amount` |
| 18 | Using named constructor arguments — e.g., `Point.make(x=1, y=2)` | Constructor arguments are positional: `Point.make(1, 2)` |
| 19 | Trying to format strings with `+` — e.g., `'prefix' + 0` | String arithmetic is not supported; sequences of strings can be concatenated with `+` only if both sides are `Seq[string]` |
| 20 | Writing multi-line expressions in updates — e.g., splitting `ite(...)` or `make_seq(...)` across lines | **All expressions must be on a single line.** The parser reads each update/guard line-by-line. A line break inside `ite(`, `make_seq(`, or `seq_fold_left(` causes an unexpected-EOF parse error. Flatten the expression onto one line, no matter how long |
| 21 | Writing multi-line `call` or `invoke` statements — e.g., `call foo(\n  arg1,\n  arg2\n)` | **`call` and `invoke` statements must be on a single line.** Splitting arguments across multiple lines causes "Expected closing ')'" parse errors. Write the entire call on one line |
| 22 | Using a variable assigned in the same transition as a `call` argument — e.g., assigning `typed_flights = ...` then `call update_reservation_flights(reservation_id, 'economy', typed_flights, ...)` in the same transition body | Because updates are parallel with the call, `typed_flights` is not yet defined when the call is evaluated. Assign the variable in a **prior state**, then use it in the call in the next state |
| 23 | Referencing a variable from a parallel update in another parallel update of the same transition — e.g., `a = $__result__.x` then `b = a + 1` in the same block | All RHS expressions see **pre-update** values. `b` will see the *old* `a`, not the newly assigned one. Split into two states: first state assigns `a`, second state computes `b = a + 1` |
| 24 | Placing a `call` inside an `invoke`'s `halted` branch — e.g., `halted => { call transfer_to_human_agents(...) goto escalated }` | The `halted` (and `accepted`) branches of an `invoke` block only support **variable updates and `goto`**. Move any tool calls to a separate state that the `halted` branch transitions to |
| 25 | Omitting braces `{ }` in `accepted`/`halted` branches — e.g., `accepted(x) => goto done` | Each branch body must be wrapped in braces: `accepted(x) => { goto done }` |
| 26 | Binding more outputs in `accepted(...)` than the sub-plan declares — e.g., `accepted(result1, result2)` when the sub-plan's `outputs` block has only one variable | The number of bindings in `accepted(...)` must exactly match the sub-plan's `outputs` declarations |
| 27 | Guessing field names on custom/union datatypes — e.g., accessing `.source` on a `Union3_CreditCard_GiftCard_Certificate` | **Do not invent field names.** Union types expose accessor fields like `left_value`, `mid_value`, `right_value` and discriminator checks like `Type.is_ctor(v)`. Consult the tool/type schema for the actual field names |
| 28 | Deeply nested `ite` chains to compute a value from many cases | Prefer splitting the logic across **multiple guarded transitions** in the same state, each leading to separate downstream states (or the same state with different variable assignments). This is clearer and avoids single-line length issues |
| 29 | Assigning a variable whose RHS references another variable assigned in the same transition that itself comes from a complex expression — creating a chain of dependencies within one transition | Break the chain: each assignment that depends on a previous one must be in a **subsequent state**. Only independent assignments (all using pre-update values) may coexist in one transition |
