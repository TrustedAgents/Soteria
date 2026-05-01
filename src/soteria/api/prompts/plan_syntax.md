# Soteria Plan Syntax — Reference

A plan is a **finite-state machine (FSM)** written as a Python function. Avoid loops whenever possible — prefer a DAG of states. Keep the plan as concise as possible while following the given policy and specifications.

---

## Full Syntax

Every plan is a top-level `def`. The plan named **`main`** is the entry point. Sub-plans are defined alongside `main` and compiled in topological order of their `uses` dependencies (leaves first, `main` last). Recursive dependencies (cycles) are not allowed.

```python
def sub_plan(param1: type1, param2: type2) -> Outputs(out1=type1):
    requires(precondition_expr)        # input preconditions
    ensures(postcondition_expr)        # output postconditions

    @state
    def first_state():                 # first @state is the initial state
        if guard_expr:
            var = call(tool, arg1, arg2)
            goto(next_state)
        else:
            goto(other_state)

    @state
    def next_state():
        ...

    accepting(done_state)              # terminal success
    halting(error_state)               # terminal failure

def main():
    uses(sub_plan)                     # declare sub-plan dependencies
    balance: int = 100                 # inputs with concrete values
    amount: int = 50

    @state
    def idle():
        ...

    accepting(done)
    halting(insufficient_funds)
```

---

## Sections

### Inputs

In the **`main` plan**, inputs are annotated assignments in the function body (before any `@state`):

```python
def main():
    amount: int = 50
    user: str = 'alice'
    enabled: bool = True
    items: list[int] = [1, 2, 3]
```

In **sub-plans**, inputs are function parameters (values come from the caller):

```python
def cancel_reservation(reservation_id: str, amount: int):
    ...
```

- String values use **single quotes**: `'alice'`
- Numeric and boolean values are bare: `50`, `3.14`, `True`
- Lists use brackets: `[1, 2, 3]`
- Only include values the user explicitly provided.

### `requires()` — Preconditions

Declares preconditions on input variables for sub-plans:

```python
def cancel(reservation_id: str, amount: int):
    requires(len(reservation_id) > 0)
    requires(amount > 0)
```

- Only meaningful for sub-plans (the `main` plan's inputs are fully concrete).
- Checked at verification time when the parent invokes the sub-plan.

### `ensures()` — Postconditions

Declares postconditions on input and output variables:

```python
def cancel(reservation_id: str) -> Outputs(refund_amount=int):
    ensures(refund_amount >= 0)
    ensures(refund_amount <= 500)
```

- Only meaningful for sub-plans that declare `Outputs`.
- Verified at compilation time at every accepting state.

### `Outputs(...)` — Return annotation

Sub-plans declare outputs via the return annotation:

```python
def cancel_reservation(reservation_id: str) -> Outputs(refund_amount=int):
    ...
```

Output variables are also plan variables and must be assigned on every path to an accepting state.

### State blocks

Each `@state`-decorated nested function defines a state. **The first `@state` function is the initial state.**

Each `@state` function should include a one-line docstring describing the step's purpose:

```python
@state
def my_state():
    """Check conditions and process the entity."""
    if x > 0:
        result = call(do_something, x, 'label')
        x = x - 1
        goto(next_state)
    else:
        goto(other_state)
```

- **Guard** (`if`/`elif`/`else`): boolean expression. Must only reference variables already assigned.
- **`else:`**: fires when none of the `if`/`elif` guards are true.
- **`var = call(tool, args)`**: invokes a tool and captures its return value. You can then access fields via `var.field` in subsequent assignments within the same branch. **`call()` is only for tools, NOT for sub-plans** — use `invoke()` for sub-plans declared in `uses()`.
- **`call(tool, args)`** (bare, no assignment): for side-effect-only tools where you don't need the return value (e.g., `call(send_message, text)`, `call(transfer_to_human_agents, reason)`).
- **NEVER use `call()` on a sub-plan name.** If the plan has `uses(update_flights)`, you must use `match invoke(update_flights, ...): case accepted(...): ... case halted(): ...` — not `call(update_flights, ...)`.
- **Updates** (`var = expr`): assignments evaluated **in parallel** after the call. All RHS expressions see *pre-update* values. To use a computed value sequentially, split into a separate state.
- **`goto(state)`**: mandatory in every branch — specifies the destination state.

**Important: each branch may contain at most ONE action** (`call`, `invoke`, `llm_eval`, or `for_each`). Multiple actions require splitting into separate states.

### Statement ordering within a branch

**CRITICAL: Statements must follow this exact order:**

```
var = call(tool, args)     # 0 or 1 action (result captured via assignment)
var = expr                 # 0+ updates (may reference the call result variable)
goto(state)                # exactly 1, must be last
```

```python
# WRONG — assignment BEFORE call (parser will reject this)
@state
def write_data():
    content: str = '{"key": "value"}'     # assignment BEFORE call - NOT ALLOWED
    call(write_file, path, content)
    goto(done)

# RIGHT — inline the value into the call
@state
def write_data():
    call(write_file, path, '{"key": "value"}')
    goto(done)

# ALSO RIGHT — compute value in a preceding state
@state
def prepare():
    content = '{"key": "value"}'
    goto(write_data)

@state
def write_data():
    call(write_file, path, content)       # content is already defined
    goto(done)
```

### Accessing call results

`call()` returns its result directly via assignment. Access fields of the result in subsequent assignments:

```python
@state
def lookup():
    res = call(get_reservation, reservation_id)
    x = res.field1
    y = res.field2
    goto(check)
```

You **cannot** use an updated variable's new value in another assignment in the same branch (updates are parallel) — split into a separate state if needed.

```python
# WRONG — b sees the pre-update value of a
@state
def compute():
    a = a + 1
    b = a * 2          # b = (old_a) * 2, NOT (old_a + 1) * 2
    goto(next)

# RIGHT — split into two states so the second reads a's new value
@state
def compute():
    a = a + 1
    goto(compute_b)

@state
def compute_b():
    b = a * 2          # a now has its post-update value
    goto(next)
```

**Common pitfall — chaining string variables in the same state:**

```python
# WRONG — output_content reads url which is assigned in the same parallel block
@state
def prepare():
    url = 'https://example.com/' + item_id
    output_content = 'link: ' + url + '\nother: ' + other   # ERROR: url not yet committed
    goto(write)

# RIGHT option A — inline the sub-expression directly (no intermediate variable)
@state
def prepare():
    output_content = 'link: https://example.com/' + item_id + '\nother: ' + other
    goto(write)

# RIGHT option B — two sequential states
@state
def prepare():
    url = 'https://example.com/' + item_id
    goto(build_content)

@state
def build_content():
    output_content = 'link: ' + url + '\nother: ' + other   # url is now available
    goto(write)
```

Reading a call result's field IS safe (the parser rewrites `res.field` so each update reads from the call's return value, not from `res`):

```python
@state
def ok():
    res = call(fetch, id)
    x = res.field1     # fine — reads from the call result
    y = res.field2     # fine — same
    goto(next)
```

### Noop transitions

A branch with no action (only updates and `goto`) is valid:

```python
@state
def decide():
    if x <= 0:
        goto(insufficient_funds)    # noop — no tool call
    else:
        total = x * price
        goto(process)               # noop with update
```

### Terminal state declarations

```python
accepting(done)
halting(aborted)
```

- **`accepting`**: the plan **correctly completed the task per policy**. This includes fulfilling the request when permitted, OR correctly rejecting/declining a request that violates policy. Policy-compliant transfers to human agents are also accepting outcomes.
- **`halting`**: execution stopped due to **errors or truly unrecoverable conditions**. Use sparingly; most policy-based rejections should be accepting states.

**CRITICAL**: `accepting()` and `halting()` are TOP-LEVEL declarations, NOT statements inside states:

```python
# WRONG — accepting/halting inside state branch
@state
def done():
    accepting(result=output)  # Parser will reject this!

# CORRECT — accepting is a top-level declaration, state uses goto
def main():
    @state
    def done():
        goto(done)  # Terminal state loops to itself
    
    accepting(done)  # Top-level declaration
```

### Foreach (`for_each`)

`for_each()` calls a tool for each element of a list, returning collected results:

```python
@state
def check_statuses():
    if len(reservation.flights) >= 1:
        statuses = for_each(f, reservation.flights,
            when=f.flight_number != '',
            do=get_flight_status(f.flight_number, f.date))
        goto(decide)
    else:
        goto(not_eligible)
```

- First arg: element variable name
- Second arg: list expression
- `when=` (optional): per-element filter (only elements passing are processed)
- `do=`: the tool call to execute per element
- Must be assigned to a variable to capture results
- Verification: tool precondition must hold for every element passing the guard

---

## Types

| Type | Example values |
|------|----------------|
| `int` | `0`, `42`, `-1` |
| `float` | `3.14`, `-0.5` |
| `bool` | `True`, `False` |
| `str` | `'hello'` (single-quoted) |
| `list[T]` | `[1, 2, 3]` |
| `dict[K, V]` | returned by tools; accessed with `d['key']` |
| Custom model | via constructor `Type.ctor(expressions)` |

---

## Expression Syntax

Expressions appear in guards, update RHS, and `call` arguments. Write standard **Python expressions**.

### Operators

| Python | Meaning |
|--------|---------|
| `x + y`, `x - y`, `x * y`, `x / y`, `x % y` | Arithmetic |
| `x > y`, `x < y`, `x >= y`, `x <= y`, `x == y`, `x != y` | Comparison |
| `x and y`, `x or y`, `not x` | Boolean logic (canonical — always write lowercase) |
| `'yes' if cond else 'no'` | Conditional (ternary) |

No chained comparisons — write `x > 0 and x < 10`, not `0 < x < 10`.

**Note**: The parser *does* expand chained comparisons internally (``a < b < c`` → ``a < b and b < c``), but for clarity and to avoid subtle bugs, always write the expanded form explicitly.

Note: diagnostics may show `AND`/`OR`/`NOT` in the compiler's internal form — that's the same operator, just displayed differently. Always write `and`/`or`/`not` in plans.

### Postfix access

| Python | Meaning |
|--------|---------|
| `v.field` | Named field of a custom datatype |
| `v[i]` | Element at integer index `i` in a list |
| `v['key']` | Value at string key in a dict |

### Lists (`list[T]`)

| Python | Meaning |
|--------|---------|
| `[e1, e2, ...]` | Construct a list (at least one element required for type inference) |
| `len(s)` | Length |
| `s[i]` | Element at index `i` |
| `s[-1]` | Last element |
| `e in s` | True if `e` appears in `s` |
| `[body for x in s]` | Map: new list with `body` applied to each element |
| `all(pred for x in s)` | True if `pred` holds for every element |
| `any(pred for x in s)` | True if `pred` holds for at least one element |
| `at_most(lambda x: pred, s, n)` | True if at most `n` elements satisfy `pred` |
| `at_least(lambda x: pred, s, n)` | True if at least `n` elements satisfy `pred` |
| `exactly(lambda x: pred, s, n)` | True if exactly `n` elements satisfy `pred` |
| `fold(lambda acc, x: body, init, s)` | Left fold |
| `s + t` | Concatenation of two lists |
| `s + e` | Append element `e` to list `s` |

**Empty lists**: You cannot write `[]` or `make_seq()` without a type — the type cannot be inferred.
**Always declare empty lists with a type annotation in the plan header:**

```python
def main():
    items: list[str] = []          # Correct - type annotated
    paths: list[str] = []          # Correct - type annotated
    counts: list[int] = []         # Correct - type annotated
    
    # WRONG: items = []            # No type annotation
    # WRONG: items = make_seq()    # No elements to infer type
```

**Additional list operations** (no Python equivalent):

| Form | Meaning |
|------|---------|
| `seq_set(s, i, v)` | New list with element at index `i` replaced by `v` |
| `seq_reverse(s)` | Reversed list |
| `seq_distinct(s)` | True if all elements are pairwise distinct |
| `seq_subset(s1, s2)` | True if every element of `s1` appears in `s2` |
| `seq_replace(s, old, new)` | Replace first occurrence of `old` with `new` in a string/sequence |
| `seq_prefixof(s1, s2)` | True if `s1` is a prefix of `s2` |
| `seq_suffixof(s1, s2)` | True if `s1` is a suffix of `s2` |

**Indexed operations** (access element index in the callback):

| Form | Meaning |
|------|---------|
| `foldi(lambda i, acc, x: body, init, s)` | Left fold with index `i` |

**Solver performance notes:**
- `len()`, `s[i]` — instant (native operations).
- `all(...)` / `any(...)` / `in` — efficient (quantifier-based).
- `[body for x in s]` — axiomatized; avoid storing results in variables (pass inline to tool calls).
- `at_most` / `at_least` / `exactly` — efficient for small `n`.
- `fold(...)` — uses recursive definitions; slower for symbolic lists. Prefer `llm_eval` for complex aggregations.

### Dicts (`dict[K, V]`)

Dicts cannot be constructed in plan code — they come from tool returns or data model fields.

| Python | Meaning |
|--------|---------|
| `d['key']` | Value at key |
| `k in d` | True if key `k` is present |
| `d.get(k, default)` | Value at key or `default` |
| `dict_remove(d, k)` | New dict with key `k` removed |
| `dict_keys_subset(d1, d2)` | True if every key in `d1` is also in `d2` |

### Custom datatypes

Suppose `Type` has a constructor `ctor` with fields `(a, b)`:

| Form | Meaning |
|------|---------|
| `Type.ctor(e1, e2)` | Construct an instance (positional args) |
| `Type.is_ctor(v)` | True if `v` was built with `ctor` |
| `v.a` | Access field `a` |

---

## Hierarchical Plans (Sub-plan Invocation)

Plans can invoke other plans using `invoke()` with `match`/`case` for outcome branching.

### Declaring outputs

Sub-plans declare their output interface with `-> Outputs(...)`. Their inputs are function parameters.

```python
def cancel_reservation(reservation_id: str) -> Outputs(refund_amount=int):
    requires(len(reservation_id) > 0)
    ensures(refund_amount >= 0)

    @state
    def lookup():
        reservation = call(get_reservation, reservation_id)
        goto(check)

    @state
    def check():
        if reservation.eligible == True:
            refund_amount = call(process_refund, reservation_id)
            goto(done)
        else:
            goto(not_eligible)

    accepting(done)
    halting(not_eligible)
```

### Declaring dependencies

Use `uses()` inside a plan to declare which sub-plans it invokes:

```python
def main():
    uses(cancel_reservation, validate_account)
    ...
```

### Invoking a sub-plan (with outcome branching)

Because sub-plans can both accept and halt, the parent must handle both outcomes using `match`/`case`:

```python
@state
def try_cancel():
    match invoke(cancel_reservation, reservation_id):
        case accepted(refund_amount):
            amount = refund_amount
            goto(refund)
        case halted():
            goto(manual_review)
```

- `match invoke(plan_name, args):` — calls the sub-plan
- `case accepted(out1, out2, ...):` — branch taken when sub-plan accepts. Output variables are bound.
- `case halted():` — branch taken when sub-plan halts. No output bindings.
- Each case must contain a `goto()` and may contain variable updates.

### Shorthand (sub-plans without halting states)

When the sub-plan has no halting states:

```python
@state
def start():
    is_valid = invoke(validate, account_id)
    goto(next_state)
```

This is equivalent to `case accepted(...)` with no `case halted()` branch.

---

## LLM-Eval (Inline LLM-Computed Values)

`llm_eval` delegates value computation to the LLM at runtime. Unlike `call()` (which invokes external tools), `llm_eval` asks the LLM to produce values satisfying a postcondition (`ensures`).

**IMPORTANT: `llm_eval` cannot call tools or fetch external data.** It can only reason over context variables passed via `infer(...)`. All data lookups MUST be done with `call()` before the `llm_eval`. Use `llm_eval` only for computations hard to express with expressions — selecting items, classifying text, extracting structured data.

### Single output

```python
@state
def extract():
    flight_number: str = llm_eval(
        infer(user_message),
        hint='Extract the airline flight number from the user message',
        ensures=len(flight_number) > 0 and len(flight_number) <= 10,
    )
    goto(lookup_flight)
```

- `var: Type` — output variable with type annotation
- `infer(arg1, arg2, ...)` — context arguments (existing plan variables) passed to the LLM
- `hint='text'` — **required**. Natural-language instruction string. Do not include format/type instructions.
- `ensures=<expr>` — **required**. A Python boolean expression the output must satisfy. Write it as a regular expression (no quotes) — it may reference the output variable and any `infer()` arguments.

### Multiple outputs

To return multiple values from a single LLM call, declare each output's type as a bare annotation, then use tuple unpacking:

```python
@state
def extract():
    item_ids: list[str]
    product_ids: list[str]
    item_ids, product_ids = llm_eval(
        infer(order),
        hint='Extract item IDs and product IDs from the order',
        ensures=len(item_ids) > 0 and len(product_ids) == len(item_ids),
    )
    goto(next)
```

The bare annotations (`item_ids: list[str]` without a value) declare the types; the tuple assignment captures all outputs from a single LLM inference.

### Optional parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hint='text'` | **required** | Natural-language instruction for the LLM |
| `ensures=<expr>` | **required** | Postcondition Python expression |
| `retries=N` | `3` | Max retries when ensures check fails |
| `model='name'` | system agent | Model identifier for this eval |

### Behavior

- **Auto-fires**: `llm_eval` transitions fire automatically when the guard is satisfied.
- **Verification**: `ensures` is treated as an axiom — downstream states can rely on it.
- **Runtime**: the ensures clause is checked concretely; failures trigger retries.

---

<!-- section: examples -->

## Full Example

```python
def main():
    balance: int = 100
    amount: int = 50
    user: str = 'alice'

    @state
    def idle():
        if balance >= amount:
            receipt = call(charge, amount)
            balance = balance - amount
            goto(done)
        else:
            goto(insufficient_funds)

    accepting(done)
    halting(insufficient_funds)
```

### Example with captured return value

```python
def main():
    user_id: str = 'u42'

    @state
    def lookup():
        account = call(get_account, user_id)
        goto(verify)

    @state
    def verify():
        if account.active == True:
            result = call(process, account)
            goto(done)
        else:
            goto(halted)

    accepting(done)
    halting(halted)
```

### Example with llm_eval

```python
def main():
    user_message: str = 'I want to cancel flight AA123 and get a refund'
    max_refund: int = 500

    @state
    def extract():
        flight_number: str = llm_eval(
            infer(user_message),
            hint='Extract the airline flight number from the message',
            ensures=len(flight_number) > 0,
        )
        goto(lookup)

    @state
    def lookup():
        reservation = call(get_reservation, flight_number)
        goto(compute_refund)

    @state
    def compute_refund():
        refund_amount: int = llm_eval(
            infer(reservation, max_refund),
            hint='Determine the appropriate refund amount based on reservation details and policy',
            ensures=refund_amount >= 0 and refund_amount <= max_refund,
        )
        goto(issue)

    @state
    def issue():
        confirmation = call(process_refund, flight_number, refund_amount)
        goto(done)

    accepting(done)
```

### Example with hierarchical plans

```python
def check_eligibility(account_id: str) -> Outputs(eligible=bool):

    @state
    def check():
        account = call(get_account, account_id)
        eligible = account.active
        goto(done)

    accepting(done)

def main():
    uses(check_eligibility)
    account_id: str = 'acc_001'
    amount: int = 50

    @state
    def start():
        match invoke(check_eligibility, account_id):
            case accepted(is_eligible):
                goto(decide)

    @state
    def decide():
        if is_eligible == True:
            receipt = call(charge, account_id, amount)
            goto(done)
        else:
            goto(rejected)

    accepting(done)
    halting(rejected)
```

---

## Verification-Friendly Patterns

<!-- end: examples -->

### Avoid storing list comprehension results in variables

Pass them directly as tool call arguments:

```python
# BAD — stored in variable, solver struggles with path condition
@state
def build():
    flight_infos = [FlightInfo.make(f.flight_number, f.date) for f in reservation.flights]
    goto(update)

@state
def update():
    if len(flight_infos) >= 1:    # solver struggles here
        result = call(update_flights, reservation_id, flight_infos)
        goto(done)

# GOOD — passed inline, guard uses source list
@state
def update():
    if len(reservation.flights) >= 1:
        result = call(update_flights, reservation_id,
            [FlightInfo.make(f.flight_number, f.date) for f in reservation.flights])
        goto(done)
```

### Use `len()` and `any()` in guards, not `fold()`

`len()` is instant. `any()` and `all()` are efficient. `fold()` is slow for verification.

### Keep list operations close to the tool call

Compute list values in the **same state** as the tool call that uses them.

### Fall back to `llm_eval` for complex computations

When an expression causes solver timeouts, use `llm_eval` with an `ensures` clause:

```python
@state
def pick():
    best: int = llm_eval(
        infer(flights),
        hint='Select the cheapest flight price',
        ensures=best >= 0 and any(f.price == best for f in flights),
    )
    goto(book)
```
