# Precondition Feasibility Mistakes

These errors occur when tool preconditions cannot be satisfied given the guard conditions.

## llm_eval ensures must satisfy downstream preconditions

If a tool requires `x != ''`, add it to the llm_eval ensures:

```python
# WRONG — llm_eval ensures doesn't guarantee selected_id != ''
@state
def select():
    selected_id: str = llm_eval(
        infer(id_list),
        hint='Pick an ID',
        ensures='selected_id in id_list'  # Missing: selected_id != ''
    )
    goto(next)

# RIGHT — add the missing constraint
@state
def select():
    selected_id: str = llm_eval(
        infer(id_list),
        hint='Pick an ID',
        ensures="selected_id != '' and selected_id in id_list"
    )
    goto(next)
```

## Guard on non-empty before using potentially empty fields

```python
# WRONG — field might be empty
@state
def check_24hrs():
    diff = call(hours_difference, reservation.created_at, now)  # created_at might be ''
    goto(decide)

# RIGHT — guard on non-empty first
@state
def check_24hrs():
    if reservation.created_at != '':
        diff = call(hours_difference, reservation.created_at, now)
        goto(decide)
    else:
        goto(cannot_determine)
```

## `in` does NOT imply non-empty

```python
# WRONG — `in` can match empty strings
ensures='chosen in options'                    # chosen could be ''

# RIGHT — add explicit non-empty check
ensures="chosen != '' and chosen in options"
```

## Check counterexample for clues

When you get a precondition error with a counterexample like `x=""`, it means the verifier found a case where x is empty. Add the corresponding `!= ''` constraint.

## Numeric preconditions

```python
# WRONG — amount could be 0 or negative
ensures='amount <= max_amount'

# RIGHT — add lower bound
ensures='amount > 0 and amount <= max_amount'
```
