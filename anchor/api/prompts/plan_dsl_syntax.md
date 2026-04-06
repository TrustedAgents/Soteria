# Anchor Plan DSL — Reference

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

- **`accepting`**: the plan succeeded. Use only after **all** actions requested by the user have been performed.
- **`halting`**: execution stopped without full completion — e.g., the task is impossible, a required condition could never be met, or control transfers to a human. If no tool can complete the task at all, make the **initial state** itself a halting state.

---

## Types

| Type | Example values |
|------|----------------|
| `int` | `0`, `42`, `-1` |
| `real` / `float` | `3.14`, `-0.5` |
| `bool` | `true`, `false` |
| `string` / `str` | `'hello'` (single-quoted) |
| `list[T]` | `make_seq(1, 2, 3)` |
| Pydantic model | via constructor call `Type.ctor(<expressions>)` |

---

## Expression Syntax

Expressions appear in guards, update RHS, and `call` arguments. Keywords are **case-sensitive**.

### Grammar

```
expr    ::= atom (op atom)*  |  NOT expr  |  (expr)
op      ::= AND | OR | > | < | >= | <= | == | != | + | - | * | / | %
postfix ::= atom ( "[" expr "]" | "." IDENTIFIER )*
atom    ::= literal | variable | "(" expr ")" | seq_atom | custom_data
          | "ite" "(" expr "," expr "," expr ")"
literal  ::= INTEGER | FLOAT | 'STRING' | true | false
variable ::= IDENTIFIER | $__result__
custom_data ::= IDENTIFIER "." IDENTIFIER "(" (expr ("," expr)*)? ")"
seq_atom ::= "make_seq"      "(" expr ("," expr)* ")"
           | "seq_len"       "(" expr ")"
           | "seq_at"        "(" expr "," expr ")"
           | "seq_extract"   "(" expr "," expr "," expr ")"
           | "seq_indexof"   "(" expr "," expr "," expr ")"
           | "seq_contains"  "(" expr "," expr ")"
           | "seq_replace"   "(" expr "," expr "," expr ")"
           | "seq_map"       "(" IDENTIFIER "->" expr "," expr ")"
           | "seq_fold_left" "(" IDENTIFIER "," IDENTIFIER "->" expr "," expr "," expr ")"
           | "seq_all"       "(" IDENTIFIER "->" expr "," expr ")"
           | "seq_any"       "(" IDENTIFIER "->" expr "," expr ")"
           | "seq_count"     "(" IDENTIFIER "->" expr "," expr ")"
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
| `NOT expr`, `expr AND expr`, `expr OR expr` | Boolean logic (uppercase required) |
| `ite(c, e1, e2)` | Conditional: `e1` if `c` else `e2`; `e1` and `e2` must have the same type |

No chained comparisons — write `x > 0 AND x < 10`, not `0 < x < 10`.

### Postfix access

| Form | Meaning |
|------|---------|
| `v.field` | Named field of a custom datatype (`field` is a bare identifier, not quoted) |
| `v[i]` | Element at integer index `i` in an array/sequence |
| `v['key']` | Value at string key in a dict |

### Sequences (`list[T]`)

| Form | Meaning |
|------|---------|
| `make_seq(e1, e2, ...)` | Construct a sequence (at least one element; all same type) |
| `s1 + s2` | Concatenation |
| `s[i]` | Element at index `i` — returns `T` |
| `seq_len(s)` | Length |
| `seq_at(s, i)` | Single-element sub-sequence at index `i` — returns `Seq[T]`, **not** `T` |
| `seq_extract(s, offset, length)` | Sub-sequence |
| `seq_contains(s, sub)` | Sequence containment test |
| `seq_indexof(s, sub, offset)` | First occurrence of `sub` from `offset`; −1 if absent |
| `seq_replace(s, src, dst)` | Replace first occurrence of `src` with `dst` |
| `seq_map(x -> body, s)` | Map `body` over each element `x` |
| `seq_fold_left(acc, x -> body, init, s)` | Left fold: accumulator `acc`, element `x`, initial value `init` |
| `seq_all(x -> body, s)` | `true` if `body` holds for every element |
| `seq_any(x -> body, s)` | `true` if `body` holds for at least one element |
| `seq_count(x -> body, s)` | Count of elements for which `body` holds |

All `seq_*` names are **reserved** — do not use them as variable names.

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
- Output variables are NOT required to have values at halting states (halting = failure).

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

`llm_eval` is a plan construct that delegates value computation to the LLM at runtime. Unlike `call` (which invokes external tools), `llm_eval` asks the LLM to produce values satisfying an inline postcondition (`ensures`). This is useful when the computation is inherently LLM-native (extraction, classification, summarization, computations for optimal values, etc.) and hard to express with DSL expressions.

At **verification time**, the `ensures` clause is assumed as an axiom — downstream states can rely on it. At **runtime**, the ensures clause is checked concretely against the LLM's output; failures trigger retries.

### Single output

```
state_label {
    [guard =>] {
        llm_eval var_name: Type = infer(arg1, arg2, ...)
            ensures { φ(var_name, arg1, arg2, ...) }
        goto next_state
    }
}
```

- `var_name: Type` — the output variable and its type (same type syntax as `inputs`).
- `infer(arg1, arg2, ...)` — context arguments (existing plan variables) passed to the LLM.
- `ensures { φ }` — boolean DSL expression that the output must satisfy. References `var_name` and args directly.

**Example — extracting a flight number:**

```
parse_request {
    {
        llm_eval flight_number: str = infer(user_message)
            ensures { seq_len(flight_number) > 0 AND seq_len(flight_number) <= 10 }
        goto lookup_flight
    }
}
```

### Multiple outputs

```
state_label {
    [guard =>] {
        llm_eval (var1: Type1, var2: Type2) = infer(arg1, ...)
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
            ensures { seq_len(flight_number) > 0 AND seq_len(passenger_name) > 0 }
        goto process
    }
}
```

### Optional clauses

These clauses can appear after `ensures` and before `goto`:

| Clause | Default | Description |
|--------|---------|-------------|
| `hint 'text'` | none | Natural-language instruction for the LLM (can also appear before `ensures`) |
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