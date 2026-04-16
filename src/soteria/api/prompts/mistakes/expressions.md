# Expression Syntax Mistakes

These errors occur when expressions have syntax or type problems.

## Boolean operators

Use Python-style `and`, `or`, `not`:

```python
# WRONG
if x > 0 && y > 0:      # && not supported
if !active:              # ! not supported

# RIGHT
if x > 0 and y > 0:
if not active:
```

## Single quotes for strings

```python
# WRONG
name == "alice"          # double quotes work but single preferred for consistency

# RIGHT
name == 'alice'
```

## No chained comparisons

```python
# WRONG
if 0 < x < 10:          # chained comparison

# RIGHT
if x > 0 and x < 10:
```

## `==` for comparison, `=` for assignment

```python
# WRONG
if x = 5:               # assignment in guard

# RIGHT
if x == 5:              # comparison
    x = x + 1           # assignment in update
```

## Field access requires correct type

```python
# WRONG — accessing field on a list
reservation.flights.flight_number   # flights is a list, not a struct

# RIGHT — index first, then access field
reservation.flights[0].flight_number
# Or use comprehension:
any(f.flight_number == target for f in reservation.flights)
```

## `in` operator for containment

```python
# `in` works for both lists and dicts
if item in items:           # list containment
if 'key' in config:         # dict key check
```

## List operations

```python
len(flights)                              # length
[f.price for f in flights]                # map
all(f.status == 'ok' for f in flights)    # all
any(f.cancelled for f in flights)         # any
'economy' in cabins                       # contains
fold(lambda acc, x: acc + x, 0, items)   # fold (sum)
at_most(lambda x: x > 0, items, 3)       # at most 3 positive
```
