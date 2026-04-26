# Plan Syntax — Quick Reference

A plan is a finite-state machine written as Python. Keep it concise.

## Structure

```python
def main():
    # Inputs (concrete values from task)
    user_id: str = 'alice'
    amount: int = 50

    @state
    def first_state():          # First @state is initial
        if guard_condition:
            result = call(tool_name, arg1, arg2)
            var = result.field   # Access return fields
            goto(next_state)
        else:
            goto(other_state)

    @state
    def next_state():
        ...

    accepting(done)             # Success terminal
    halting(error)              # Failure terminal
```

## Rules

1. **One action per branch**: Each `if`/`elif`/`else` branch can have at most ONE `call()`, `invoke()`, `llm_eval()`, or `for_each()`. Split into separate states for multiple actions.

2. **Statement order**: `action` -> `updates` -> `goto` (action optional, goto required)

3. **Every branch ends with `goto(state)`**

4. **Updates are parallel**: All RHS see pre-update values. Split states for sequential updates.

## Actions

```python
# Tool call
result = call(tool_name, arg1, arg2)

# LLM inference (when computation is hard to express)
var: Type = llm_eval(
    infer(context_var1, context_var2),
    hint='What to compute',
    ensures=len(var) > 0,    # Required postcondition
)

# Iterate over list
results = for_each(elem, items_list,
    when=elem.valid == True,
    do=process_item(elem.id))

# Invoke sub-plan
match invoke(sub_plan, args):
    case accepted(output):
        goto(success_state)
    case halted():
        goto(failure_state)
```

## Expressions

| Syntax | Meaning |
|--------|---------|
| `len(s)` | Length of list/string |
| `e in s` | Element in list |
| `s[i]` | Index access |
| `v.field` | Field access |
| `d['key']` | Dict key access |
| `x if cond else y` | Conditional |
| `all(pred for x in s)` | All satisfy |
| `any(pred for x in s)` | Any satisfies |

## Types

`int`, `float`, `bool`, `str`, `list[T]`, `dict[K,V]`, custom models via `Type.ctor(args)`

## Common Mistakes

- Missing type annotation: `items: list[str] = []` not `items = []`
- Action before update: Put `call()` first, then assignments
- Multiple actions in one branch: Split into separate `@state` functions
- Missing `goto()`: Every branch must end with `goto(state)`
