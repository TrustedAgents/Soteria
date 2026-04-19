# Foreach Mistakes

These errors occur when using `for_each` blocks in plans.

## Missing guard (when clause)

Every `for_each` needs a `when` guard if you want to filter elements:

```python
# WRONG — processes ALL elements, including invalid ones
result = for_each(item, items, do=process(item))

# RIGHT — filter with when clause
result = for_each(item, items, when=item.status == 'active', do=process(item))
```

## Using for_each result as a scalar

`for_each` returns a list of results, not a single value:

```python
# WRONG — result is a list, not a single value
r = for_each(item, items, do=process(item))
if r.status == 'ok':  # ERROR: list has no .status

# RIGHT — use all/any to check aggregate
r = for_each(item, items, do=process(item))
if all(x.status == 'ok' for x in r):
```

## Referencing outer variables in do expression

The `do` expression can only reference the loop variable and plan-level variables. Do not introduce new local bindings inside `do`:

```python
# WRONG — intermediate assignment inside do
result = for_each(item, items, do=(temp = compute(item), finish(temp)))

# RIGHT — single tool call per element
result = for_each(item, items, do=process(item))
```

## Postcondition violations on individual elements

Each tool call inside `for_each` is checked against the tool's postcondition contract. If a single element causes a postcondition failure, the entire `for_each` halts. Ensure the `when` guard filters out elements that would violate the tool's preconditions.

## Empty list produces empty result

If the input list is empty or the `when` guard filters out all elements, `for_each` returns an empty list. Make sure subsequent states handle the empty-list case.
