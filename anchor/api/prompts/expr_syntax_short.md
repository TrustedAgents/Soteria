# Expression DSL — Quick Reference

Used in: `guard`, `input_constraints` (plan variables), `contract.pre`/`post` (param names).
Keywords are **case-sensitive**: `AND`, `OR`, `NOT`, `true`, `false`.

## Grammar
```
expr    ::= atom (op atom)*  |  NOT expr  |  (expr)
op      ::= AND | OR | > | < | >= | <= | == | != | + | - | * | / | %
postfix ::= atom ( "[" expr "]" | "." IDENTIFIER )*
atom    ::= literal | variable | "(" expr ")" | seq_atoms
seq_atoms ::= "make_seq"        "(" expr ("," expr)* ")"
            | "seq_len"         "(" expr ")"
            | "seq_at"          "(" expr "," expr ")"
            | "seq_extract"     "(" expr "," expr "," expr ")"
            | "seq_indexof"     "(" expr "," expr "," expr ")"
            | "seq_contains"    "(" expr "," expr ")"
            | "seq_prefixof"    "(" expr "," expr ")"
            | "seq_suffixof"    "(" expr "," expr ")"
            | "seq_replace"     "(" expr "," expr "," expr ")"
            | "seq_map"         "(" IDENTIFIER "|->" expr "," expr ")"
            | "seq_mapi"        "(" IDENTIFIER "," IDENTIFIER "|->" expr "," expr ")"
            | "seq_fold_left"   "(" IDENTIFIER "," IDENTIFIER "|->" expr "," expr "," expr ")"
            | "seq_fold_lefti"  "(" IDENTIFIER "," IDENTIFIER "," IDENTIFIER "|->" expr "," expr "," expr ")"
            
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

## Sequence operations
- `make_seq(e1, e2, ...)` — construct a sequence literal; result sort is `Seq[T]` inferred from `e1`
- `seq + seq` — concatenation (`seq.++`)
- `seq[idx]` — element at index (`seq.nth`); returns an element, not a sub-sequence
- `seq_len(s)` — number of elements (`seq.len`)
- `seq_at(s, i)` — single-element sub-sequence at index i (`seq.at`); returns `Seq[T]`, not `T`
- `seq_extract(s, offset, length)` — sub-sequence (`seq.extract`)
- `seq_indexof(s, sub, offset)` — first occurrence of sub starting from offset, −1 if absent (`seq.indexof`)
- `seq_contains(s, sub)` — boolean containment test (`seq.contains`)
- `seq_prefixof(pre, s)` — boolean: is `pre` a prefix of `s`? (`seq.prefixof`)
- `seq_suffixof(suf, s)` — boolean: is `suf` a suffix of `s`? (`seq.suffixof`)
- `seq_replace(s, src, dst)` — replace first occurrence of `src` with `dst` (`seq.replace`)
- `seq_map(x |-> body, s)` — map `body` (with bound element `x`) over `s`
- `seq_mapi(i, x |-> body, s)` — map with index `i` and element `x`
- `seq_fold_left(acc, x |-> body, init, s)` — left fold with accumulator `acc` and element `x`
- `seq_fold_lefti(i, acc, x |-> body, init, s)` — left fold with index `i`, accumulator `acc`, element `x`
- All `seq_*` names are **reserved** — do not use them as variable names
- Note that it does not perform string formatting, i.e., you cannot write expressions such as `'string' + 0`

## Examples
```
balance >= amount AND status == 'active'          -- guard
amount > 0 AND amount <= limit                    -- pre
$__result__ >= 0 AND $__result__ == balance - amount  -- post
$__result__[0] >= 0                               -- post with array result
payment.amount > 0                                -- post with datatype field
obj.inner.value > 5                               -- nested field access
NOT (status == 'error' OR retries >= 3)           -- compound
make_seq(1, 2, 3)[0] == 1                              -- sequence literal, index access
make_seq('a', 'b') + make_seq('c') == result_seq       -- sequence concatenation
seq_len(result_seq) >= 1                               -- length check
seq_contains(result_seq, make_seq('a'))                -- containment
seq_extract(result_seq, 0, 2) == make_seq('a', 'b')   -- sub-sequence
seq_map(x |-> x + 1, nums)                            -- map: increment each element
seq_fold_left(acc, x |-> acc + x, 0, nums)            -- fold: sum of sequence
```

## Common mistakes
- Use `AND`/`OR`/`NOT` (uppercase), not `and`/`or`/`not`
- `$__result__` only in `post`, not in `pre` or guards
- Array index is int (`arr[0]`); dict key is string (`d['key']`)
- Field after `.` is bare identifier, not quoted: `p.amount` not `p.'amount'`
- Use `==` for equality, not `=`; no chained comparisons — write `x > 0 AND x < 10`
- `make_seq` requires at least one element (sort cannot be inferred from an empty literal)
- All elements in `make_seq(...)` must have the same sort
- `seq_at(s, i)` returns a one-element `Seq[T]`, not `T`; use `s[i]` to get the element
- All `seq_*` function names are reserved — do not use them as variable names
