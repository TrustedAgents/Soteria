# Expression DSL — Quick Reference

Used in: `guard`, `input_constraints` (plan variables), `contract.pre`/`post` (param names).
Keywords are **case-sensitive**: `AND`, `OR`, `NOT`, `true`, `false`, `select`, `proj`.

## Grammar
```
expr  ::= atom (op atom)*  |  NOT expr  |  (expr)
op    ::= AND | OR | > | < | >= | <= | == | != | + | - | * | / | %
atom  ::= literal | variable | select(expr,expr) | proj(expr,IDENT)
literal  ::= INTEGER | FLOAT | 'STRING' | true | false
variable ::= IDENTIFIER | $__result__
```
Precedence (high→low): unary/parens → `*/%` → `+-` → comparisons → `NOT` → `AND` → `OR`

## Variables
- **Guards / input_constraints**: use plan variable names directly — `balance >= 100`
- **contract.pre/post**: use param names from `contract.params` — `amount > 0 AND amount <= limit`
- **`$__result__`**: return value of the action — only valid inside `post`, not in `pre` or guards

## Built-ins
- `select(arr, idx)` — read array/dict element; `arr_*` uses int index, `dict_*` uses string key
- `proj(record, field)` — extract named field from a custom datatype; field is a bare identifier

## Examples
```
balance >= amount AND status == 'active'          -- guard
amount > 0 AND amount <= limit                    -- pre
$__result__ >= 0 AND $__result__ == balance - amount  -- post
select($__result__, 0) >= 0                       -- post with array result
proj(payment, amount) > 0                         -- post with datatype field
NOT (status == 'error' OR retries >= 3)           -- compound
```

## Common mistakes
- Use `AND`/`OR`/`NOT` (uppercase), not `and`/`or`/`not`
- `$__result__` only in `post`, not in `pre` or guards
- Array index is int (`select(arr, 0)`); dict key is string (`select(d, 'key')`)
- `proj` field is bare identifier, not quoted: `proj(p, amount)` not `proj(p, 'amount')`
- Use `==` for equality, not `=`; no chained comparisons — write `x > 0 AND x < 10`
