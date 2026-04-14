# Expression Syntax Mistakes

These errors occur when DSL expressions have syntax or type problems.

## Boolean operators are UPPERCASE
```
# WRONG
x > 0 and y < 10

# RIGHT
x > 0 AND y < 10
```

## Equality uses `==`, not `=`
```
# WRONG (this is assignment)
status = 'ok'

# RIGHT (this is comparison)
status == 'ok'
```

## Strings use single quotes
```
# WRONG
status == "active"

# RIGHT
status == 'active'
```

## No chained comparisons
```
# WRONG
0 < x < 10

# RIGHT
x > 0 AND x < 10
```

## Lists use make_seq, not brackets
```
# WRONG
items = [1, 2, 3]

# RIGHT
items = make_seq(1, 2, 3)
```

## Field access uses bare identifiers
```
# WRONG
obj.'field_name'

# RIGHT
obj.field_name
```

## Constructor arguments are positional
```
# WRONG
Point.make(x=1, y=2)

# RIGHT
Point.make(1, 2)
```

## Not all list[X] types are available

Only use `list[T]` types that are explicitly listed in the available types. The verifier doesn't auto-create list types:
```
# WRONG — if list[Reservation] is not in the types list
reservations: list[Reservation]

# RIGHT — use the singular type and work with it via tool calls
reservation: Reservation
```

## Everything must be on a single line

DSL guards, expressions, and call arguments must NOT span multiple lines with `\n` line breaks inside strings:
```
# WRONG — newline embedded in expression
"guard": "x > 0\n  AND y > 0"

# RIGHT — single line
"guard": "x > 0 AND y > 0"
```
