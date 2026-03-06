# Expression DSL Syntax

The Anchor expression DSL is used in four places:

| Location | Field | Scope of variables |
| -------- | ----- | ------------------ |
| **Guard** | `transition.guard` | Plan variables declared in `variables` |
| **Input constraint** | `input_constraints[var]` | Plan variables declared in `variables` |
| **Precondition** | `contract.pre` | Action parameters (as named in `contract.params`) |
| **Postcondition** | `contract.post` | Action parameters + `$__result__` |

All expressions are parsed into Z3 formulas and checked symbolically by the verifier.

---

## Grammar

```
expr     ::= or_expr
or_expr  ::= and_expr ("OR"  and_expr)*
and_expr ::= not_expr ("AND" not_expr)*
not_expr ::= "NOT" not_expr | cmp_expr
cmp_expr ::= add_expr (cmp_op add_expr)?
add_expr ::= mul_expr (("+"|"-") mul_expr)*
mul_expr ::= atom    (("*"|"/"|"%") atom)*
atom     ::= "(" expr ")"
           | "select" "(" expr "," expr ")"
           | "proj"   "(" expr "," IDENTIFIER ")"
           | literal
           | variable

cmp_op   ::= ">" | "<" | ">=" | "<=" | "==" | "!="
literal  ::= INTEGER | FLOAT | STRING | "true" | "false"
variable ::= "$__result__" | IDENTIFIER
```

Keywords (`AND`, `OR`, `NOT`, `true`, `false`, `select`, `proj`) are
**case-sensitive** and must be written in the exact casing shown.

---

## Operators

### Logical operators (highest-level, lowest precedence)

| Operator | Meaning          | Example |
| -------- | ---------------- | ------- |
| `OR`     | Logical disjunction | `x > 0 OR y > 0` |
| `AND`    | Logical conjunction | `x > 0 AND y > 0` |
| `NOT`    | Logical negation (prefix, unary) | `NOT done` |

### Comparison operators

Produce a boolean. Both operands must have compatible types.

| Operator | Meaning | Example |
| -------- | ------- | ------- |
| `>`      | Greater than | `balance > 0` |
| `<`      | Less than | `retries < 3` |
| `>=`     | Greater than or equal | `score >= 100` |
| `<=`     | Less than or equal | `n <= limit` |
| `==`     | Equal | `status == 'ok'` |
| `!=`     | Not equal | `mode != 'dry_run'` |

### Arithmetic operators

| Operator | Meaning | Example |
| -------- | ------- | ------- |
| `+`      | Addition | `balance + fee` |
| `-`      | Subtraction or unary negation | `total - cost`, `-1` |
| `*`      | Multiplication | `price * qty` |
| `/`      | Division | `total / n` |
| `%`      | Modulo | `index % size` |

### Operator precedence (high to low)

1. Unary minus / parentheses / atoms
2. `*`, `/`, `%`
3. `+`, `-`
4. `>`, `<`, `>=`, `<=`, `==`, `!=`
5. `NOT`
6. `AND`
7. `OR`

Use parentheses `( )` to override the default precedence.

---

## Literals

| Kind    | Syntax | Example |
| ------- | ------ | ------- |
| Integer | Bare digits | `42`, `0`, `-7` |
| Float   | Digits `.` Digits | `3.14`, `-0.5` |
| Boolean | `true` or `false` | `true`, `false` |
| String  | Single or double-quoted | `'hello'`, `"world"` |

---

## Variables

### Plan variables (guards, input constraints)

Any identifier declared in the plan's `variables` map may be used directly by name:

```
balance >= 100
retries < max_retries AND status == 'pending'
```

Variables are typed according to their declared type. Using a variable with the
wrong type in a comparison (e.g. comparing an `int` to a `string`) will cause a
Z3 type error at verification time.

### Contract parameters (pre/postconditions)

In a contract's `pre` and `post` expressions, use the parameter names from
`contract.params` directly:

```json
{
  "params": [{"name": "amount", "type": "int"}, {"name": "limit", "type": "int"}],
  "result_type": "int",
  "pre":  "amount > 0 AND amount <= limit",
  "post": "$__result__ == limit - amount"
}
```

### `$__result__` (postconditions only)

`$__result__` is a reserved identifier that refers to the return value of the action.
It is only in scope inside `post` expressions. Its type is determined by
`contract.result_type`.

```
"post": "$__result__ >= 0"
"post": "$__result__ == a + b"
"post": "NOT ($__result__ == 'error')"
```

Do **not** use `$__result__` in `pre` expressions or guards — it is undefined there.

---

## Built-in functions

### `select(array, index)`

Read an element from an array or dictionary variable:

```
select(prices, 0)           -- first element of array variable 'prices'
select(lookup, 'key')       -- value for 'key' in dict variable 'lookup'
select($__result__, 0)          -- first element of a returned array
```

| Argument | Type requirement |
| -------- | ---------------- |
| `array`  | Must be an `array_*` or `dict_*` typed variable |
| `index`  | `int` for `array_*`; `string` for `dict_*` |

There is no `store` (array write) function in the DSL. Array construction should
be handled inside the tool callable; the contract can then constrain the output via
`select`.

### `proj(record, field)`

Project a named field out of a variable whose type is a **custom datatype**
(registered via `register_datatype` or built with `to_z3_datatype`):

```
proj(payment, amount)                   -- extract the 'amount' field from 'payment'
proj(payment, source) == 'gift_card'    -- compare the 'source' field
proj($__result__, id)                   -- access 'id' on a datatype return value
proj(proj(order, shipping), city)       -- nested projection
```

| Argument | Type requirement |
| -------- | ---------------- |
| `record` | Must have a custom datatype sort (declared in the type environment) |
| `field`  | A bare identifier — must exactly match one of the accessor names of the datatype |

The field name is resolved at parse time by inspecting the sort of `record`.  If
the sort is not a datatype, or the field name does not exist, a `SyntaxError` is
raised with the list of available field names.

---

## Examples by context

### Guard (transition fires when balance is sufficient)

```
balance >= amount AND status == 'active'
```

### Input constraint (initial balance must be positive and bounded)

```
balance > 0 AND balance <= 10000
```

### Precondition (action is only called with valid arguments)

```
amount > 0 AND amount <= limit
```

### Postcondition (action result is consistent with inputs)

```
$__result__ >= 0 AND $__result__ == balance - amount
```

### Postcondition with array result (first element is non-negative)

```
select($__result__, 0) >= 0
```

### Compound boolean logic

```
(x > 0 AND y > 0) OR (x < 0 AND y < 0)
NOT (status == 'error' OR retries >= 3)
```

---

## Type rules summary

| Expression type | Operand types required |
| --------------- | ---------------------- |
| `a AND b` | both `bool` |
| `a OR b`  | both `bool` |
| `NOT a`   | `bool` |
| `a == b`, `a != b` | both same type |
| `a > b`, `a < b`, `a >= b`, `a <= b` | both numeric (`int`, `real`) |
| `a + b`, `a - b`, `a * b`, `a / b`, `a % b` | both numeric |
| `select(a, i)` | `a` must be array/dict, `i` must match index type |
| `proj(r, f)` | `r` must have a custom datatype sort; `f` must be a valid field name |

Mixing incompatible types (e.g. `int + string`) causes a Z3 sort error at
verification time, not at submission time.

---

## Common mistakes

| Mistake | Fix |
| ------- | --- |
| `and` / `or` / `not` (lowercase) | Use uppercase: `AND`, `OR`, `NOT` |
| `result` instead of `$__result__` | Use the reserved keyword `$__result__` in postconditions |
| `$__result__` in a guard or precondition | `$__result__` is only available in `post` |
| `select(arr, "key")` on an `array_int` | Arrays are int-indexed; use `select(arr, 0)` |
| `select(d, 0)` on a `dict_int` | Dicts are string-keyed; use `select(d, 'key')` |
| Chained comparisons: `0 < x < 10` | Write `x > 0 AND x < 10` |
| `==` vs `=` for equality | Use `==` (single `=` is not valid) |
| `proj(payment, 'amount')` (quoted field) | Field is a bare identifier: `proj(payment, amount)` |
| `proj(balance, field)` where `balance` is `int` | `proj` only works on custom datatype variables, not primitives |
| Field name typo in `proj` | A `SyntaxError` is raised listing the available field names |
