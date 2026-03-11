# Expression DSL — Quick Reference

Used in: `guard`, `input_constraints` (plan variables), `contract.pre`/`post` (param names).
Keywords are **case-sensitive**: `AND`, `OR`, `NOT`, `true`, `false`.

## Grammar
```
expr    ::= atom (op atom)*  |  NOT expr  |  (expr)
op      ::= AND | OR | > | < | >= | <= | == | != | + | - | * | / | %
postfix ::= atom ( "[" expr "]" | "." IDENTIFIER )*
atom    ::= literal | variable | "(" expr ")"
          | "make_seq" "(" expr ("," expr)* ")"
literal  ::= INTEGER | FLOAT | 'STRING' | true | false
variable ::= IDENTIFIER | $__result__
```
Precedence (high→low): postfix (`[]`, `.`) → unary/parens → `*/%` → `+-` → comparisons → `NOT` → `AND` → `OR`

## Variables
- **Guards / input_constraints**: use plan variable names directly — `balance >= 100`
- **contract.pre/post**: use param names from `contract.params` — `amount > 0 AND amount <= limit`
- **`$__result__`**: return value of the action — only valid inside `post`, not in `pre` or guards

## Postfix operators
- `expr[idx]` — read array/dict element; `arr_*` uses int index, `dict_*` uses string key
- `expr.field` — extract named field from a custom datatype; field is a bare identifier

## Sequence literal
- `make_seq(e1, e2, ...)` — construct a sequence from one or more expressions of the same sort; result sort is `Seq[T]` where `T` is inferred from `e1`
- Sequences support `+` for concatenation and `[idx]` for element access
- `make_seq` is **reserved** — do not use it as a variable name

## Examples
```
balance >= amount AND status == 'active'          -- guard
amount > 0 AND amount <= limit                    -- pre
$__result__ >= 0 AND $__result__ == balance - amount  -- post
$__result__[0] >= 0                               -- post with array result
payment.amount > 0                                -- post with datatype field
obj.inner.value > 5                               -- nested field access
NOT (status == 'error' OR retries >= 3)           -- compound
make_seq(1, 2, 3)[0] == 1                         -- sequence literal, index access
make_seq('a', 'b') + make_seq('c') == result_seq  -- sequence concatenation
```

## Common mistakes
- Use `AND`/`OR`/`NOT` (uppercase), not `and`/`or`/`not`
- `$__result__` only in `post`, not in `pre` or guards
- Array index is int (`arr[0]`); dict key is string (`d['key']`)
- Field after `.` is bare identifier, not quoted: `p.amount` not `p.'amount'`
- Use `==` for equality, not `=`; no chained comparisons — write `x > 0 AND x < 10`
- `make_seq` requires at least one element (sort cannot be inferred from an empty literal)
- All elements in `make_seq(...)` must have the same sort
- `make_seq` is reserved — do not use it as a variable name
