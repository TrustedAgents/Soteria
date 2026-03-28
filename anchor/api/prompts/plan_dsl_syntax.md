# Anchor Plan DSL — Reference

A plan is a **finite-state machine (FSM)**. Avoid loops whenever possible — prefer a linear chain of states. The DSL compiles to the Anchor JSON format.

---

## Full Syntax

```
inputs {
    <name>: <type> = <expr>
    ...
}

<state_label> {                          # ← first block is the initial state
    [<guard_expr> =>] {
        [call <tool>(<arg>, ...)]
        [<var> = <expr>]
        ...
        goto <state_label>
    }
    ...                                  # multiple guarded arms allowed
}

... more state blocks ...

accepting <state_label>                  # terminal success state
halting   <state_label>                  # terminal halting state
```

---

## Sections

### `inputs` block

Declares variables that are **available at the initial state** (i.e., user-provided inputs). Every variable here must have an initial value.

```
inputs {
    amount:  int    = 50
    user:    string = 'alice'
    enabled: bool   = true
    items:   list[int] = make_seq(1, 2, 3)
}
```

- String values must be wrapped in **single quotes**: `'alice'`
- Numeric and boolean values are written bare: `50`, `3.14`, `true`
- Lists use `make_seq(v1, v2, ...)`: `make_seq(1, 2, 3)`
- Only include values the user explicitly provided. Do **not** put computed values here.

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
- **`call`**: invokes a tool. Arguments are DSL expressions (variables, literals, arithmetic). After a call, the special variable `$__result__` holds the tool's return value and can *only* be used in update expressions of the same transition body.
`$__result__` is only available in current state and will *not* be propagated to downstream states. Use `Updates` (described next) to store it to a variable if it will be used later.
- **Updates** (`<var> = <expr>`): assignments evaluated **in parallel** after the call. All RHS expressions see the *pre-update* values (see mistake #7 below). Use `$__result__` to capture the tool's return value (e.g., `account = $__result__`).
- **`goto`**: mandatory in every transition body — specifies the destination state.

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
| `seq_contains(s, sub)` | Boolean containment test |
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

## Full Example

```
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
```

### Example with captured return value

```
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
```