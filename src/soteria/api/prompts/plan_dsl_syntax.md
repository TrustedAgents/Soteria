# Soteria Plan DSL — Reference

A plan is a **finite-state machine (FSM)**. Avoid loops whenever possible — prefer a DAG of states. You should keep the plan as concise as possible, as long as it follows the given policy and specifications.

---

## Full Syntax

Every plan is wrapped in a named `plan` block. The plan named **`main`** is the entry point. Sub-plans are defined alongside `main` in the same string and compiled in topological order of their `uses` dependencies (leaves first, `main` last). Recursive dependencies (cycles) are not allowed.

```
plan <name> {                            # sub-plan (invoked by other plans)
    inputs { <name>: <type> ... }        # type-only (no concrete values)
    [requires { <precondition> ... }]    # input preconditions
    [outputs { <name>: <type> ... }]     # required for plans invoked as sub-plans
    [ensures { <postcondition> ... }]    # output postconditions (checked at accepting states)
    <state blocks, accepting, halting>
}

plan main {                              # ← entry point
    [uses <dep1>, <dep2>]                # declare sub-plan dependencies
    inputs { ... }

    <state_label> {                      # first state block is the initial state
        [<guard_expr> =>] {
            [call <tool>(<arg>, ...)]
            [<var> = <expr>]
            ...
            goto <state_label>
        }
        ...                              # multiple guarded arms allowed
    }

    ... more state blocks ...

    accepting <state_label>              # terminal success state
    halting   <state_label>              # terminal halting state
}
```

---

## Sections

### `inputs` block

Declares variables that are **available at the initial state**.

In the **`main` plan**, inputs have concrete initial values (user-provided):

```
inputs {
    amount:  int    = 50
    user:    string = 'alice'
    enabled: bool   = true
    items:   list[int] = make_seq(1, 2, 3)
}
```

In **sub-plans**, inputs declare types only (values come from the caller):

```
inputs {
    reservation_id: str
    amount: int
}
```

- String values must be wrapped in **single quotes**: `'alice'`
- Numeric and boolean values are written bare: `50`, `3.14`, `true`
- Lists use `make_seq(v1, v2, ...)`: `make_seq(1, 2, 3)`
- Only include values the user explicitly provided. Do **not** put computed values here.

### `requires` block

Declares **preconditions** on input variables for sub-plans. Each line is a boolean expression over input variables. These become the sub-plan's contract precondition.

```
requires {
    amount > 0
    seq_len(reservation_id) > 0
}
```

- Only meaningful for sub-plans (the `main` plan's inputs are fully concrete).
- Preconditions are checked at verification time when the parent invokes the sub-plan.

### `ensures` block

Declares **postconditions** on input and output variables for sub-plans. Each line is a boolean expression over input and output variables. These predicates must hold at every accepting state of the sub-plan.

```
ensures {
    refund_amount >= 0
    refund_amount <= original_amount
}
```

- Only meaningful for sub-plans that declare `outputs`.
- Postconditions are verified at compilation time: the verifier checks that each ensures predicate is implied by the state context at every accepting state.
- When the sub-plan is invoked by a parent plan, ensures predicates strengthen the derived contract's postcondition, giving the parent stronger guarantees about the sub-plan's results.

### State blocks

Each named block defines a state and its outgoing transitions. **The first block is the initial state.**

```
my_state {
    x > 0 => {
        call do_something(x, 'label')
        x = x - 1
        goto next_state
    }
    x <= 0 => {
        goto other_state
    }
}
```

- **Guard** (`<expr> =>`): boolean expression evaluated before the transition fires. Must only reference variables that are **already assigned a value** (e.g., in initial state or an earlier state) when this state is entered.
- **`otherwise =>`**: special guard that matches when **none** of the other guards in the same state are true. Equivalent to `NOT(g1 OR g2 OR ...)`. Each state may have at most one `otherwise` arm.
- **`call`**: invokes a tool. Arguments are DSL expressions (variables, literals, arithmetic). After a call, the special variable `$__result__` holds the tool's return value and can *only* be used in update expressions of the same transition body.
`$__result__` is only available in current state and will *not* be propagated to downstream states (dropped after `goto`). Use `Updates` (described next) to store it to a variable if it will be used later.
- **Updates** (`<var> = <expr>`): assignments evaluated **in parallel** after the call. All RHS expressions see the *pre-update* values (see mistake #7 below). Use `$__result__` to capture the tool's return value (e.g., `account = $__result__`).
- **`goto`**: mandatory in every transition body — specifies the destination state.

**`otherwise` guard** (fires when no other guard in this state is true):

```
my_state {
    x > 0 => {
        call do_something(x, 'label')
        x = x - 1
        goto next_state
    }
    otherwise => {
        goto fallback
    }
}
```

**Unconditional transition** (no guard — always fires):

```
my_state {
    {
        call foo(x)
        goto next
    }
}
```

### Terminal state declarations

States with no outgoing transitions are declared as one-liners (no block body needed):

```
accepting done
halting   aborted
```

- **`accepting`**: the plan **correctly completed the task per policy**. This includes: (1) fulfilling the user's request when permitted, OR (2) correctly rejecting/declining a request that violates policy (e.g., informing the user they cannot cancel because eligibility criteria are not met). Policy-compliant transfers to human agents for legitimate reasons (user requests transfer, policy requires escalation) are also accepting outcomes.
- **`halting`**: execution stopped due to **errors or truly unrecoverable conditions** — e.g., required data cannot be obtained, the task is fundamentally impossible, or a critical system failure. Use halting sparingly; most policy-based rejections should be accepting states. If no tool can complete the task at all, make the **initial state** itself a halting state.

### Foreach (iterate tool calls over a list)

`foreach` calls a tool for each element of a list, collecting results. It auto-fires (like `llm_eval`). The verifier checks preconditions universally — no unrolling needed.

```
state {
    guard => {
        foreach <elem> in <list_expr> [when <elem_guard>] {
            call <tool>(<args using elem>)
        }
        results_var = $__foreach_results__
        goto next_state
    }
}
```

- `foreach` body: exactly one `call`. No `goto`, no updates inside.
- `when guard`: optional per-element filter (only elements passing the guard are processed).
- `$__foreach_results__`: list of tool return values, one per element processed. Must be assigned to a named variable. Not propagated to downstream states (like `$__result__`).
- Verification: `ForAll(i, 0 <= i < len AND guard(list[i]) => Pre_tool(args[i]))` — the tool's precondition must hold for every element passing the guard.

**Example — check flight statuses:**

```
check_statuses {
    seq_len(reservation.flights) >= 1 => {
        foreach f in reservation.flights when f.flight_number != '' {
            call get_flight_status(f.flight_number, f.date)
        }
        statuses = $__foreach_results__
        goto decide
    }
    otherwise => { goto not_eligible }
}

decide {
    seq_any(s -> s == 'cancelled', statuses) => {
        amount = 100 * seq_len(reservation.passengers)
        goto send
    }
    otherwise => { goto not_eligible }
}
```

---

## Types

| Type | Example values |
|------|----------------|
| `int` | `0`, `42`, `-1` |
| `real` / `float` | `3.14`, `-0.5` |
| `bool` | `true`, `false` |
| `string` / `str` | `'hello'` (single-quoted) |
| `list[T]` | `make_seq(1, 2, 3)` |
| `dict[K, V]` | returned by tools; accessed with `d['key']` |
| Pydantic model | via constructor call `Type.ctor(<expressions>)` |

---

## Expression Syntax

Expressions appear in guards, update RHS, and `call` arguments. Keywords are **case-sensitive**.

### Grammar

```
expr    ::= atom (op atom)*  |  NOT expr  |  (expr)
op      ::= AND | OR | > | < | >= | <= | == | != | + | - | * | / | %
postfix ::= atom ( "[" expr "]" | "." IDENTIFIER )*
atom    ::= literal | variable | "(" expr ")" | seq_atom | list_atom | dict_atom
          | custom_data | "ite" "(" expr "," expr "," expr ")"
literal  ::= INTEGER | FLOAT | 'STRING' | true | false
variable ::= IDENTIFIER | $__result__
custom_data ::= IDENTIFIER "." IDENTIFIER "(" (expr ("," expr)*)? ")"
seq_atom ::= "make_seq"       "(" expr ("," expr)* ")"
           | "seq_len"        "(" expr ")"
           | "seq_at"         "(" expr "," expr ")"
           | "seq_extract"    "(" expr "," expr "," expr ")"
           | "seq_indexof"    "(" expr "," expr "," expr ")"
           | "seq_contains"   "(" expr "," expr ")"
           | "seq_map"        "(" IDENTIFIER "->" expr "," expr ")"
           | "seq_mapi"       "(" IDENTIFIER "," IDENTIFIER "->" expr "," expr ")"
           | "seq_fold_left"  "(" IDENTIFIER "," IDENTIFIER "->" expr "," expr "," expr ")"
           | "seq_fold_lefti" "(" IDENTIFIER "," IDENTIFIER "," IDENTIFIER "->" expr "," expr "," expr ")"
           | "seq_all"        "(" IDENTIFIER "->" expr "," expr ")"
           | "seq_any"        "(" IDENTIFIER "->" expr "," expr ")"
           | "count_at_most"  "(" IDENTIFIER "->" expr "," expr "," INTEGER ")"
           | "count_at_least" "(" IDENTIFIER "->" expr "," expr "," INTEGER ")"
           | "count_equals"   "(" IDENTIFIER "->" expr "," expr "," INTEGER ")"
           | "seq_head"       "(" expr ")"
           | "seq_last"       "(" expr ")"
           | "seq_set"        "(" expr "," expr "," expr ")"
           | "seq_reverse"    "(" expr ")"
           | "seq_distinct"   "(" expr ")"
           | "seq_subset"     "(" expr "," expr ")"
dict_atom ::= "has_key"          "(" expr "," expr ")"
            | "dict_get_or"      "(" expr "," expr "," expr ")"
            | "dict_remove"      "(" expr "," expr ")"
            | "dict_keys_subset" "(" expr "," expr ")"
```

Precedence (high → low): postfix (`[]`, `.`) → unary/parens → `* / %` → `+ -` → comparisons → `NOT` → `AND` → `OR`

### Literals and variables

| Form | Meaning |
|------|---------|
| `x` | Current value of declared variable `x` |
| `42`, `3.14` | Integer / float literal |
| `true`, `false` | Boolean literal |
| `'hello'` | String literal (single quotes required) |
| `$__result__` | Return value of the preceding `call` — **only valid in update expressions, not guards** |

### Operators

| Form | Meaning |
|------|---------|
| `x + y`, `x - y`, `x * y`, `x / y`, `x % y` | Arithmetic |
| `x > y`, `x < y`, `x >= y`, `x <= y`, `x == y`, `x != y` | Comparison / equality |
| `NOT expr`, `expr AND expr`, `expr OR expr` | Boolean logic (both `AND`/`and`, `OR`/`or`, `NOT`/`not` accepted) |
| `ite(c, e1, e2)` | Conditional: `e1` if `c` else `e2`; `e1` and `e2` must have the same type |

No chained comparisons — write `x > 0 AND x < 10`, not `0 < x < 10`.

### Postfix access

| Form | Meaning |
|------|---------|
| `v.field` | Named field of a custom datatype (`field` is a bare identifier, not quoted) |
| `v[i]` | Element at integer index `i` in a list |
| `v['key']` | Value at string key in a dict |

### Lists (`list[T]`)

Lists are finite, indexed collections. Internally they are backed by Z3 Arrays with a tracked length, so indexing and length are efficient (native Array theory).

| Form | Meaning |
|------|---------|
| `make_seq(e1, e2, ...)` | Construct a list (at least one element; all same type) |
| `s1 + s2` | Concatenation of two lists |
| `s + e` | Append element `e` to list `s` |
| `s[i]` | Element at index `i` — returns `T` |
| `seq_len(s)` | Length (integer) |
| `seq_at(s, i)` | Same as `s[i]` — element at index `i`, returns `T` |
| `seq_extract(s, offset, length)` | Sub-list starting at `offset` with given `length` |
| `seq_contains(s, elem)` | `true` if `elem` appears in `s` |
| `seq_indexof(s, elem, offset)` | Index of first occurrence of `elem` from `offset`; −1 if absent |
| `seq_map(x -> body, s)` | New list with `body` applied to each element `x` |
| `seq_mapi(i, x -> body, s)` | Like `seq_map` but the lambda also receives the index `i` |
| `seq_fold_left(acc, x -> body, init, s)` | Left fold: accumulator `acc`, element `x`, initial value `init` |
| `seq_fold_lefti(i, acc, x -> body, init, s)` | Like `seq_fold_left` but the lambda also receives the index `i` |
| `seq_all(x -> pred, s)` | `true` if `pred` holds for every element |
| `seq_any(x -> pred, s)` | `true` if `pred` holds for at least one element |
| `count_at_most(x -> pred, s, n)` | `true` if at most `n` elements satisfy `pred` (`n` must be a constant integer) |
| `count_at_least(x -> pred, s, n)` | `true` if at least `n` elements satisfy `pred` (`n` must be a constant integer) |
| `count_equals(x -> pred, s, n)` | `true` if exactly `n` elements satisfy `pred` (`n` must be a constant integer) |
| `seq_head(s)` | First element — same as `s[0]` |
| `seq_last(s)` | Last element — same as `s[seq_len(s) - 1]` |
| `seq_set(s, i, v)` | New list with element at index `i` replaced by `v` (length preserved) |
| `seq_reverse(s)` | Reversed list |
| `seq_distinct(s)` | `true` if all elements are pairwise distinct |
| `seq_subset(s1, s2)` | `true` if every element of `s1` appears somewhere in `s2` (set-subset) |

**Solver reasoning:**
- `seq_map` / `seq_mapi` are axiomatized — the solver reasons about the result via generated axioms (length preservation and element-wise correspondence). Properties like `seq_len(seq_map(f, s)) == seq_len(s)` are provable from the axioms.
- `seq_all` / `seq_any` / `seq_contains` use quantifiers — the solver can reason about them directly.
- `count_at_most` / `count_at_least` / `count_equals` use existential quantification over distinct indices — efficient for small constant bounds.
- `seq_fold_left` / `seq_indexof` use recursive or axiomatic definitions — the solver can unfold them for concrete lists. For symbolic lists the solver may require more time.

**String overloading:** `seq_len`, `seq_at`, `seq_extract`, `seq_contains`, `seq_indexof`, `seq_prefixof`, `seq_suffixof` also work on `string` values (using Z3's native string theory). The dispatch is automatic based on argument type.

All `seq_*` names are **reserved** — do not use them as variable names.

### Dicts (`dict[K, V]`)

Dicts are finite key-value mappings. They cannot be constructed in the DSL — they come from tool return values or data model fields. Access is via bracket notation with a quoted key.

| Form | Meaning |
|------|---------|
| `d['key']` | Value at string key `'key'` in dict `d` |
| `has_key(d, k)` | `true` if key `k` is present in dict `d` |
| `dict_get_or(d, k, default)` | Value at key `k` if present, otherwise `default` |
| `dict_remove(d, k)` | New dict with key `k` removed |
| `dict_keys_subset(d1, d2)` | `true` if every key in `d1` is also in `d2` |

The solver tracks which keys are present. When a dict is returned by a tool, only the keys actually present in the return value are marked as present. Use `has_key` in guards and ensures clauses to constrain values to valid keys.

### Custom datatypes

Suppose `Type` has a constructor `ctor` with fields `(a, b)`:

| Form | Meaning |
|------|---------|
| `Type.ctor(e1, e2)` | Construct an instance — arguments are **positional**, matching constructor parameter order |
| `Type.is_ctor(v)` | `true` if `v` was built with `ctor` |
| `v.a` | Access field `a` of `v` (postfix dot) |

Zero-argument constructors: `Type.ctor()`.

---

## Hierarchical Plans (Sub-plan Invocation)

Plans can invoke other plans defined in the same string using the `invoke` keyword. Sub-plans are treated as composite actions with derived contracts — their internal actions are invisible to the parent plan.

### Declaring outputs

Plans invoked as sub-plans must declare their output interface with an `outputs` block. Their `inputs` declare types only (no concrete values) since arguments come from the caller. Optional `requires` blocks specify input preconditions. Optional `ensures` blocks specify output postconditions.

```
plan cancel_reservation {
    inputs {
        reservation_id: string
    }

    requires {
        seq_len(reservation_id) > 0
    }

    outputs {
        refund_amount: int
    }

    ensures {
        refund_amount >= 0
    }

    lookup {
        {
            call get_reservation(reservation_id)
            reservation = $__result__
            goto check
        }
    }

    check {
        reservation.eligible == true => {
            call process_refund(reservation_id)
            refund_amount = $__result__
            goto done
        }
        reservation.eligible == false => {
            goto not_eligible
        }
    }

    accepting done
    halting not_eligible
}
```

- **`outputs`**: Declares the variables that constitute the plan's external interface. Only declared outputs participate in the derived contract.
- **`requires`**: Preconditions on inputs — become the sub-plan contract's precondition.
- **`ensures`**: Postconditions on inputs and outputs — verified at every accepting state, and become part of the sub-plan contract's postcondition when invoked by a parent plan.
- Output variables must be assigned a value on every path to an accepting state.
- Output variables are NOT required to have values at halting states (halting indicates the plan could not proceed).

### Declaring sub-plan dependencies

Use `uses` inside a plan block to declare which sub-plans it invokes:

```
plan main {
    uses cancel_reservation, validate_account
    ...
}
```

### Invoking a sub-plan (with outcome branching)

Because sub-plans can both accept and halt, the parent must handle both outcomes:

```
plan main {
    uses cancel_reservation

    inputs {
        reservation_id: string = 'res_001'
    }

    try_cancel {
        invoke cancel_reservation(reservation_id) {
            accepted(refund_amount) => {
                amount = refund_amount
                goto refund
            }
            halted => {
                goto manual_review
            }
        }
    }

    refund {
        {
            call issue_refund(amount)
            goto done
        }
    }

    accepting done
    halting manual_review
}
```

- `invoke plan_name(args) { ... }` — calls the sub-plan with the given arguments.
- `accepted(out1, out2, ...) => { ... }` — branch taken when the sub-plan reaches an accepting state. Output variables from the sub-plan's `outputs` block are bound to the names in parentheses.
- `halted => { ... }` — branch taken when the sub-plan reaches a halting state. No output bindings.
- Each branch must contain a `goto` and may contain variable updates.

### Shorthand (sub-plans without halting states)

When the sub-plan has no halting states, a simpler form is allowed:

```
state {
    {
        invoke validate(account_id)
        is_valid = $__result__
        goto next
    }
}
```

This is equivalent to `accepted($__result__) => { ... }` with no `halted` branch.

---

## LLM-Eval (Inline LLM-Computed Values)

`llm_eval` is a plan construct that delegates value computation to the LLM at runtime. Unlike `call` (which invokes external tools), `llm_eval` asks the LLM to produce values satisfying an inline postcondition (`ensures`).

**IMPORTANT: `llm_eval` cannot call tools or fetch external data.** It can only reason over the context variables passed to it via `infer(...)`. All data lookups (user profiles, reservation details, flight searches, etc.) MUST be done with `call` before the `llm_eval`. Use `llm_eval` only as an escape hatch for computations that are hard to express with DSL expressions — such as selecting items from a list, classifying text, extracting structured data, or making judgment calls that require LLM reasoning.

At **verification time**, the `ensures` clause is assumed as an axiom — downstream states can rely on it. At **runtime**, the ensures clause is checked concretely against the LLM's output; failures trigger retries.

### Single output

```
state_label {
    [guard =>] {
        llm_eval var_name: Type = infer(arg1, arg2, ...) {
            hint 'Natural-language instruction describing what to compute'
            ensures { φ(var_name, arg1, arg2, ...) }
            [<var> = <expr>]
            goto next_state
        }
    }
}
```

- `var_name: Type` — the output variable and its type (same type syntax as `inputs`).
- `infer(arg1, arg2, ...)` — context arguments (existing plan variables, not expressions) passed to the LLM.
- `hint 'text'` — **required**. Natural-language instruction for the LLM describing what to compute. Do not include format or type instructions (those are generated automatically).
- `ensures { φ }` — boolean DSL expression that the output must satisfy. References `var_name` and args directly. The ensures clause can reference any variable in scope, including fields via dot access.
- **Updates after ensures** — optional variable assignments (e.g., `payment_id = chosen`) that reference the llm_eval output. These are compiled as part of the transition's update.

**Example — extracting a flight number:**

```
parse_request {
    {
        llm_eval flight_number: str = infer(user_message) {
            hint 'Extract the airline flight number from the user message'
            ensures { seq_len(flight_number) > 0 AND seq_len(flight_number) <= 10 }
            goto lookup_flight
        }
    }
}
```

**Example — selecting a payment method from a dict:**

```
select_payment {
    {
        llm_eval chosen: str = infer(user) {
            hint 'Select a payment method ID from the user profile to use for this transaction'
            ensures { has_key(user.payment_methods, chosen) AND chosen != '' }
            payment_id = chosen
            goto update_flights
        }
    }
}
```

### Multiple outputs

```
state_label {
    [guard =>] {
        llm_eval (var1: Type1, var2: Type2) = infer(arg1, ...)
            hint 'Describe what the LLM should compute'
            ensures { φ(var1, var2, arg1, ...) }
        goto next_state
    }
}
```

Parentheses around the output list distinguish multi-output from single-output. Each output variable is automatically declared as a plan variable.

**Example — extracting structured info:**

```
extract_info {
    {
        llm_eval (flight_number: str, passenger_name: str) = infer(user_message)
            hint 'Extract the flight number and passenger name from the user message'
            ensures { seq_len(flight_number) > 0 AND seq_len(passenger_name) > 0 }
        goto process
    }
}
```

### Optional clauses

These clauses can appear after `ensures` and before `goto`:

| Clause | Default | Description |
|--------|---------|-------------|
| `hint 'text'` | **required** | Natural-language instruction for the LLM (can also appear before `ensures`) |
| `retries N` | 3 | Max retries when ensures check fails |
| `model 'name'` | system agent | Model identifier for this eval (dispatched via `llm_eval_fn`) |

**Example with all options:**

```
classify {
    {
        llm_eval intent: str = infer(user_message, valid_intents)
            hint 'Classify the user intent into one of the valid categories'
            ensures { seq_contains(valid_intents, make_seq(intent)) }
            retries 5
            model 'gpt-4o-mini'
        goto route
    }
}
```

### Behavior

- **Auto-fires**: `llm_eval` transitions fire automatically when the system enters a state with a guard-satisfied `llm_eval` transition. The agent does not need to request it.
- **Prompt construction**: The system constructs a prompt including the output type specification, context argument values, the `hint` (if any), and the constraint (ensures clause). Format/type instructions are generated automatically — do not include them in the hint.
- **Verification**: The `ensures` clause is treated as a postcondition with `pre = true`. The verifier propagates it to downstream path conditions, and optionally checks satisfiability.

---

## Full Example

```
plan main {
    inputs {
        balance: int    = 100
        amount:  int    = 50
        user:    string = 'alice'
    }

    idle {
        balance >= amount => {
            call charge(amount)
            balance = balance - amount
            goto done
        }
        balance < amount => {
            goto insufficient_funds
        }
    }

    accepting done
    halting   insufficient_funds
}
```

### Example with captured return value

```
plan main {
    inputs {
        user_id: string = 'u42'
    }

    vars {
        account: AccountInfo
    }

    lookup {
        {
            call get_account(user_id)
            account = $__result__
            goto verify
        }
    }

    verify {
        account.active == true => {
            call process(account)
            goto done
        }
        account.active == false => {
            goto halted
        }
    }

    accepting done
    halting   halted
}
```

### Example with llm_eval

```
plan main {
    inputs {
        user_message: str = 'I want to cancel flight AA123 and get a refund'
        max_refund: int = 500
    }

    extract {
        {
            llm_eval flight_number: str = infer(user_message)
                hint 'Extract the airline flight number from the message'
                ensures { seq_len(flight_number) > 0 }
            goto lookup
        }
    }

    lookup {
        {
            call get_reservation(flight_number)
            reservation = $__result__
            goto compute_refund
        }
    }

    compute_refund {
        {
            llm_eval refund_amount: int = infer(reservation, max_refund)
                hint 'Determine the appropriate refund amount based on the reservation details and policy'
                ensures { refund_amount >= 0 AND refund_amount <= max_refund }
            goto issue
        }
    }

    issue {
        {
            call process_refund(flight_number, refund_amount)
            goto done
        }
    }

    accepting done
}
```

### Example with hierarchical plans

```
plan check_eligibility {
    inputs {
        account_id: string
    }

    outputs {
        eligible: bool
    }

    check {
        {
            call get_account(account_id)
            eligible = $__result__.active
            goto done
        }
    }

    accepting done
}

plan main {
    uses check_eligibility

    inputs {
        account_id: string = 'acc_001'
        amount: int = 50
    }

    start {
        invoke check_eligibility(account_id) {
            accepted(is_eligible) => {
                goto decide
            }
        }
    }

    decide {
        is_eligible == true => {
            call charge(account_id, amount)
            goto done
        }
        is_eligible == false => {
            goto rejected
        }
    }

    accepting done
    halting   rejected
}
```

---

## Verification-Friendly Patterns

The plan verifier uses Z3 SMT solving. Some patterns are efficient for the solver; others cause timeouts. Follow these guidelines:

### Avoid storing `seq_map` results in intermediate variables

When the verifier propagates value summaries through states, expressions containing `seq_map` on complex datatypes create formulas too large for the solver. Instead, **pass `seq_map` results directly as tool call arguments** in the same transition.

```
# BAD — seq_map stored in variable, then referenced in a later state guard.
# The solver must reason about the Lambda expression in the path condition.
build {
    flight_infos = seq_map(f -> FlightInfo.make(f.flight_number, f.date), reservation.flights)
    goto update
}
update {
    seq_len(flight_infos) >= 1 => {   # solver struggles here
        call update_reservation_flights(reservation_id, cabin, flight_infos, payment_id)
        goto done
    }
}

# GOOD — seq_map passed inline as a tool argument. Guard uses the source list.
update {
    seq_len(reservation.flights) >= 1 => {
        call update_reservation_flights(reservation_id, cabin,
            seq_map(f -> FlightInfo.make(f.flight_number, f.date), reservation.flights),
            payment_id)
        goto done
    }
}
```

The same applies to `seq_map` with `ite` for conditional element updates:

```
# GOOD — seq_map with ite passed directly to tool call
update_name {
    seq_any(p -> p.first_name == old_first AND p.last_name == old_last, reservation.passengers) => {
        call update_reservation_passengers(reservation_id,
            seq_map(p -> ite(p.first_name == old_first AND p.last_name == old_last,
                             Passenger.make(p.first_name, new_last, p.dob), p),
                    reservation.passengers))
        goto done
    }
}
```

### Use `seq_len` and `seq_any` in guards, not `seq_fold_left`

`seq_len` is a simple accessor (instant for the solver). `seq_any` and `seq_all` use quantifiers that Z3 handles well. `count_at_most` / `count_at_least` / `count_equals` use bounded existential quantification (efficient for small `n`). But `seq_fold_left` uses recursive definitions that can slow verification.

```
# GOOD — seq_any in guard (quantifier-based, efficient)
seq_any(f -> f.flight_number == target, flights) => { ... }

# GOOD — seq_len in guard (accessor, instant)
seq_len(reservation.flights) >= 1 => { ... }

# GOOD — count_at_most in guard (bounded existential, efficient)
count_at_most(p -> p.first_name == 'Alice', passengers, 1) => { ... }
```

### Keep list operations close to the tool call

If you need to compute a value from a list (e.g., sum of prices via `seq_fold_left`), do it in the **same state** as the tool call that uses the result, not in a prior state.

### Split states for type resolution, not for list processing

When a tool call returns a complex type (e.g., `Reservation`), you must split into a separate state to access its fields (updates see pre-update values). But **don't** create extra intermediate states for list transformations — keep the transformation and the tool call together.

```
# GOOD — split only for type resolution
start {
    { call get_reservation_details(reservation_id)
      reservation = $__result__
      goto update }
}
update {
    reservation.user_id == user_id => {
        call update_reservation_passengers(reservation_id,
            seq_map(p -> Passenger.make(p.first_name, new_last, p.dob),
                    reservation.passengers))
        goto done
    }
}

# BAD — unnecessary intermediate state for seq_map
start { ... goto build }
build {
    mapped = seq_map(...)  # stored in variable → value summary grows
    goto update
}
update {
    seq_len(mapped) >= 1 => { ...  # solver struggles with mapped in path condition
    }
}
```

### Fall back to `llm_eval` for complex computations

When a DSL expression causes solver timeouts, use `llm_eval` with an `ensures` clause instead. The verifier trusts `ensures` as an axiom without proving how the value was computed; the runtime checks it concretely.

```
# Instead of: best = seq_fold_left(acc, f -> ite(f.price < acc, f.price, acc), 99999, flights)
# Use llm_eval:
pick {
    {
        llm_eval best: int = infer(flights) {
            ensures { best >= 0 AND seq_any(f -> f.price == best, flights) }
            goto book
        }
    }
}
```