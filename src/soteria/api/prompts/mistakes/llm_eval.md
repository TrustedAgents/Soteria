# llm_eval Best Practices

These guidelines help you use `llm_eval` correctly.

## llm_eval CANNOT call tools

It only reasons over variables passed via `infer(...)`:
```
# WRONG — llm_eval can't fetch data
llm_eval user_data: UserInfo = infer() { ... }

# RIGHT — call tool first, then use llm_eval to process
get_data {
    { call get_user(user_id)
      user = $__result__
      goto select }
}
select {
    llm_eval chosen: str = infer(user) {
        hint 'Select the best option from user data'
        ensures { ... }
        goto done
    }
}
```

## Use guards/expressions when possible, llm_eval as escape hatch

```
# WRONG — llm_eval for simple comparison
llm_eval is_premium: bool = infer(user) {
    ensures { is_premium == (user.tier == 'gold') }
}

# RIGHT — just use a guard
user.tier == 'gold' => { goto premium_path }
otherwise => { goto standard_path }
```

## Keep ensures minimal and verifiable

Only constrain properties you can check against `infer(...)` arguments.

## Ensure ensures satisfies ALL downstream needs

If the llm_eval output will be used by a tool, ensure the ensures clause guarantees the tool's precondition:
```
# WRONG — selected_id could be empty
llm_eval selected_id: str = infer(id_list) {
    ensures { seq_contains(id_list, selected_id) }
    goto fetch
}

# RIGHT — add ALL needed constraints
llm_eval selected_id: str = infer(id_list) {
    ensures { selected_id != '' AND seq_contains(id_list, selected_id) }
    goto fetch
}
```
