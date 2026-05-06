# llm_eval Best Practices

These guidelines help you use `llm_eval` correctly.

## Type annotation is REQUIRED

Every `llm_eval` output must have a type annotation. The parser rejects `llm_eval` without it.

```python
# WRONG — no type annotation
@state
def extract():
    result_data = llm_eval(               # Missing type annotation!
        infer(data),
        hint='Extract key information',
        ensures=result_data != '',
    )
    goto(next)

# RIGHT — type annotation on the variable
@state
def extract():
    result_data: str = llm_eval(          # str type annotated
        infer(data),
        hint='Extract key information',
        ensures=result_data != '',
    )
    goto(next)

# RIGHT — multiple outputs with separate type annotations
@state
def extract():
    name: str
    age: int
    name, age = llm_eval(
        infer(document),
        hint='Extract name and age',
        ensures=name != '' and age >= 0,
    )
    goto(next)
```

## llm_eval CANNOT call tools

`llm_eval` only reasons over context variables passed via `infer(...)`. All data lookups must be done with `call()` before `llm_eval`:

```python
# WRONG — llm_eval can't fetch data
@state
def select():
    chosen: str = llm_eval(
        infer(user_id),            # user_id alone has no reservation data
        hint='Select the best flight',
        ensures=chosen != '',
    )
    goto(book)

# RIGHT — fetch data first, then use llm_eval
@state
def lookup():
    reservation = call(get_reservation, user_id)
    goto(select)

@state
def select():
    chosen: str = llm_eval(
        infer(reservation),        # now llm_eval has the data
        hint='Select the best flight from the reservation',
        ensures=chosen != '',
    )
    goto(book)
```

## ensures must satisfy downstream preconditions

If a tool requires `x != ''`, add it to the `llm_eval` ensures:

```python
# WRONG — `in` doesn't imply non-empty
@state
def select():
    selected_id: str = llm_eval(
        infer(id_list),
        hint='Pick an ID',
        ensures=selected_id in id_list,
    )
    goto(use)

# RIGHT — add the non-empty constraint
@state
def select():
    selected_id: str = llm_eval(
        infer(id_list),
        hint='Pick an ID',
        ensures=selected_id != '' and selected_id in id_list,
    )
    goto(use)
```

## hint is required

```python
# WRONG — missing hint
flight_number: str = llm_eval(
    infer(user_message),
    ensures=len(flight_number) > 0,
)

# RIGHT
flight_number: str = llm_eval(
    infer(user_message),
    hint='Extract the airline flight number from the user message',
    ensures=len(flight_number) > 0,
)
```

## ensures is a Python expression, not a string

```python
# WRONG — quoting the expression as a string makes it harder to read
ensures='len(flight_number) > 0'

# RIGHT — write it as a plain Python expression
ensures=len(flight_number) > 0
```

The expression can reference the output variable (`flight_number` here) and any `infer()` arguments. Python doesn't evaluate it at parse time — it's captured as an AST and checked against LLM outputs at runtime.
