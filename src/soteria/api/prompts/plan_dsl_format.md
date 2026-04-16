# Plan DSL — Quick Reference for Generation

Generate plans as DSL text. The plan named `main` is the entry point.

## Structure

```
plan main {
    uses sub_plan1, sub_plan2          # declare sub-plan dependencies (if invoking any)

    inputs {
        var1: type = value             # concrete values for main plan
        var2: type = 'string_value'    # strings use single quotes
    }

    vars {
        intermediate: Type             # intermediate variables
    }

    first_state {                      # first state block is initial state
        guard_expr => {
            call tool_name(arg1, arg2)
            result_var = $__result__   # capture tool return value
            goto next_state
        }
        otherwise => {
            goto fallback_state
        }
    }

    next_state {
        {                              # unconditional (no guard)
            call another_tool(x)
            goto done
        }
    }

    accepting done                     # success terminal
    halting failed                     # failure terminal
}
```

## Key Rules

1. **First state block is initial state** — no explicit declaration needed
2. **Every transition needs `goto`** — specifies destination state
3. **`$__result__`** — captures tool return value, only valid in same transition
4. **Guards** — `expr =>` for conditional, `otherwise =>` for default, omit for unconditional
5. **String literals** — use single quotes: `'hello'`
6. **Boolean operators** — either uppercase or lowercase: `AND`, `OR`, `NOT` or `and`, `or`, `not`

## Types

| Type | Example |
|------|---------|
| `int` | `42`, `-1` |
| `real` | `3.14` |
| `bool` | `true`, `false` |
| `str` / `string` | `'hello'` |
| `list[T]` | `make_seq(1, 2, 3)` |
| Custom | `Reservation`, `User`, etc. |

## Tool Calls

```
state {
    guard => {
        call tool_name(arg1, arg2, 'literal')
        var = $__result__
        goto next
    }
}
```

## Sub-plan Invocation

When invoking a sub-plan, you MUST:
1. Declare it in `uses` at the top of your plan
2. Handle both `accepted` and `halted` outcomes (if sub-plan has halting states)

```
plan main {
    uses cancel_flight                 # REQUIRED: declare dependency

    inputs { ... }

    do_cancel {
        invoke cancel_flight(user_id, reservation_id, reason) {
            accepted(cancellation_result) => {
                result = cancellation_result
                goto done
            }
            halted => {
                goto transfer_to_human
            }
        }
    }

    accepting done
    halting transfer_to_human
}
```

## LLM Eval (delegate decision to LLM)

Use for selections/classifications that need LLM reasoning. Cannot call tools.

```
select_flight {
    {
        llm_eval chosen: Flight = infer(available_flights, preferences) {
            hint 'Select the best flight based on user preferences'
            ensures { seq_contains(available_flights, chosen) }
            goto book
        }
    }
}
```

- `hint` is **required** — natural language instruction
- `ensures` — postcondition the output must satisfy
- `infer(args)` — context variables passed to LLM

## Foreach (iterate over list)

```
cancel_segments {
    seq_len(flights) >= 1 => {
        foreach f in flights when f.status != 'cancelled' {
            call cancel_segment(f.id)
        }
        results = $__foreach_results__
        goto done
    }
}
```

## Common Expressions

| Expression | Meaning |
|------------|---------|
| `seq_len(list)` | List length |
| `seq_contains(list, elem)` | Element in list? |
| `seq_all(x -> pred, list)` | All elements satisfy pred? |
| `seq_any(x -> pred, list)` | Any element satisfies pred? |
| `v.field` | Field access |
| `v[i]` | List index |
| `has_key(dict, key)` | Key exists in dict? |
| `ite(cond, then, else)` | Conditional expression |

## Sub-plan Template

Sub-plans have `inputs` (no values), optional `outputs`, `requires`, `ensures`:

```
plan cancel_flight {
    inputs {
        user_id: str
        reservation_id: str
        reason: str
    }

    requires {
        user_id != ''
        reservation_id != ''
    }

    outputs {
        cancellation_result: Reservation
    }

    ensures {
        cancellation_result.status == Optional_Literal.some('cancelled')
    }

    lookup {
        {
            call get_reservation_details(reservation_id)
            reservation = $__result__
            goto verify
        }
    }

    verify {
        reservation.user_id != user_id => {
            goto unauthorized
        }
        otherwise => {
            call cancel_reservation(reservation_id)
            cancellation_result = $__result__
            goto done
        }
    }

    accepting done
    halting unauthorized
}
```

## Critical Mistakes to Avoid

1. **Missing `uses`** — if you invoke a sub-plan, declare it: `uses cancel_flight`
2. **Missing `goto`** — every transition body must end with `goto state`
3. **Wrong quotes** — strings use single quotes `'text'`, not double quotes
4. **Inconsistent boolean op casing** — `and`/`or`/`not` and `AND`/`OR`/`NOT` are both valid; use one style consistently
5. **Using $__result__ in guards** — only valid in update expressions after `call`
6. **Forgetting halted branch** — if sub-plan has halting states, handle `halted =>`
