"""JSON v2 → PlanDef parser.

Simplified JSON schema that maps 1:1 to DSL constructs.
See prompts/plan_json_v2_format.md for the full specification.

Key differences from v1:
  - States grouped by name (dict), not flat transitions list
  - Invoke is one object with accepted/halted branches
  - Args are DSL expression strings, not {var:x}/{literal:y}
  - $result instead of $__result__
  - No noop action, null fields, or empty arrays
"""
from __future__ import annotations

import json
from typing import Any

from soteria.utils.schemas import (
    ForeachDef,
    LLMEvalDef,
    LLMEvalOutputDef,
    PlanDef,
    SubPlanCallDef,
    TransitionDef,
)


def is_v2_format(data: dict) -> bool:
    """Detect if JSON data uses v2 format.

    v2: has 'states' as dict mapping state names to transitions
    v1: has 'transitions' as flat list
    """
    if "plans" in data:
        plans = data["plans"]
        if plans and isinstance(plans[0], dict):
            return "states" in plans[0] and isinstance(plans[0].get("states"), dict)
    elif "states" in data and isinstance(data.get("states"), dict):
        return True
    return False


def json_v2_to_plan_defs(raw: str | dict) -> dict[str, PlanDef]:
    """Parse JSON v2 format into PlanDef objects.

    Accepts:
      {"plans": [...]}  — multi-plan wrapper
      [plan, ...]       — bare list
      plan              — single plan
    """
    if isinstance(raw, str):
        raw = raw.strip()
        # Strip markdown fences
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            raw = raw.rsplit("```", 1)[0].strip()
        data: Any = json.loads(raw)
    else:
        data = raw

    if isinstance(data, dict) and "plans" in data:
        plan_list = data["plans"]
    elif isinstance(data, list):
        plan_list = data
    elif isinstance(data, dict) and "name" in data:
        plan_list = [data]
    else:
        raise ValueError(
            f"Expected JSON with 'plans' key, a list, or single plan object. "
            f"Got: {type(data).__name__}"
        )

    plans: dict[str, PlanDef] = {}
    for i, pd in enumerate(plan_list):
        if not isinstance(pd, dict):
            raise ValueError(f"plans[{i}] must be a dict, got {type(pd).__name__}")
        pdef = _parse_plan_v2(pd)
        if pdef.name in plans:
            raise ValueError(f"Duplicate plan name: '{pdef.name}'")
        plans[pdef.name] = pdef

    return plans


def _parse_plan_v2(d: dict) -> PlanDef:
    """Parse a single v2 plan object."""
    name = d.get("name")
    if not name:
        raise ValueError("Plan missing required 'name' field")

    # Variables: combine inputs, vars, outputs
    inputs: dict[str, str] = d.get("inputs", {})
    vars_block: dict[str, str] = d.get("vars", {})
    outputs: dict[str, str] = d.get("outputs", {})

    variables: dict[str, str] = {}
    variables.update(inputs)
    variables.update(vars_block)
    variables.update(outputs)

    # Initial values (for main plan)
    initial_values: dict[str, str] = d.get("initial_values", {})
    initial_ctx = {k: str(v) for k, v in initial_values.items()}

    # Input names in order
    input_names = list(inputs.keys())

    # Contract clauses
    requires: list[str] = d.get("requires", [])
    ensures: list[str] = d.get("ensures", [])
    uses: list[str] = d.get("uses", [])

    # Terminal states
    accepting: list[str] = d.get("accepting", [])
    halting: list[str] = d.get("halting", [])

    # Parse states and transitions
    states_dict: dict[str, list[dict]] = d.get("states", {})

    # State order: keys of states dict, plus terminals
    states: list[str] = list(states_dict.keys())
    for s in accepting + halting:
        if s not in states:
            states.append(s)

    # Parse transitions
    transitions: list[TransitionDef] = []
    for src, trans_list in states_dict.items():
        for t in trans_list:
            transitions.extend(_parse_transition_v2(src, t, name))

    return PlanDef(
        name=name,
        states=states,
        initial_state=states[0] if states else "",
        accepting=accepting,
        halting=halting,
        variables=variables,
        transitions=transitions,
        initial_ctx=initial_ctx,
        input_names=input_names,
        requires=requires,
        ensures=ensures,
        uses=uses,
        outputs=outputs,
    )


def _parse_transition_v2(src: str, t: dict, plan_name: str) -> list[TransitionDef]:
    """Parse a v2 transition object.

    May return multiple TransitionDefs for invoke (accepted + halted branches).
    """
    dst = t.get("goto")
    if not dst and "invoke" not in t:
        raise ValueError(f"Plan '{plan_name}' state '{src}': transition missing 'goto'")

    # Guard
    guard: str | None = None
    if "when" in t:
        guard = t["when"]
    elif t.get("otherwise"):
        guard = "otherwise"

    # Variable updates
    update = _normalize_update(t.get("set", {}))

    # Dispatch by transition type
    if "invoke" in t:
        return _parse_invoke_v2(src, t, guard, plan_name)
    elif "llm_eval" in t:
        return [_parse_llm_eval_v2(src, dst, t, guard, update, plan_name)]
    elif "foreach" in t:
        return [_parse_foreach_v2(src, dst, t, guard, update, plan_name)]
    else:
        # Simple call or noop
        action = t.get("call", "noop")
        args = _normalize_args(t.get("args", []))

        return [TransitionDef(
            src=src,
            dst=dst,
            action=action,
            args=args,
            guard=guard,
            update=update,
        )]


def _parse_invoke_v2(src: str, t: dict, guard: str | None, plan_name: str) -> list[TransitionDef]:
    """Parse an invoke transition into accepted + halted TransitionDefs."""
    sub_plan = t["invoke"]
    args = _normalize_args(t.get("args", []))

    sub_plan_call = SubPlanCallDef(plan_name=sub_plan, args=args)
    action = f"__invoke__{sub_plan}"

    transitions: list[TransitionDef] = []

    # Accepted branch
    if "accepted" in t:
        acc = t["accepted"]
        transitions.append(TransitionDef(
            src=src,
            dst=acc["goto"],
            action=action,
            args=args,
            guard=guard,
            update=_normalize_update(acc.get("set", {})),
            sub_plan_call=sub_plan_call,
            invoke_outcome="accepted",
            invoke_output_bindings=acc.get("outputs", []),
        ))

    # Halted branch
    if "halted" in t:
        halt = t["halted"]
        transitions.append(TransitionDef(
            src=src,
            dst=halt["goto"],
            action=action,
            args=args,
            guard=guard,
            update=_normalize_update(halt.get("set", {})),
            sub_plan_call=sub_plan_call,
            invoke_outcome="halted",
        ))

    if not transitions:
        raise ValueError(
            f"Plan '{plan_name}' state '{src}': invoke '{sub_plan}' "
            f"must have at least 'accepted' or 'halted' branch"
        )

    return transitions


def _parse_llm_eval_v2(
    src: str, dst: str, t: dict, guard: str | None,
    extra_update: dict[str, str], plan_name: str
) -> TransitionDef:
    """Parse an llm_eval transition."""
    le = t["llm_eval"]

    # Handle single or multiple outputs
    output = le.get("output")
    type_ = le.get("type")

    if isinstance(output, list):
        outputs = [
            LLMEvalOutputDef(name=n, type=tp)
            for n, tp in zip(output, type_ if isinstance(type_, list) else [type_] * len(output))
        ]
    else:
        outputs = [LLMEvalOutputDef(name=output, type=type_)]

    llm_eval_def = LLMEvalDef(
        outputs=outputs,
        args=le.get("from", []),
        ensures=le.get("ensures", "true"),
        hint=le.get("hint"),
        retries=le.get("retries", 3),
        model=le.get("model"),
    )

    # Build update dict: implicit output assignments + extra updates
    update: dict[str, str] = {}
    for o in outputs:
        if len(outputs) == 1:
            update[o.name] = "$__result__"
        else:
            update[o.name] = f"$__result__._f_{o.name}"
    update.update(extra_update)

    return TransitionDef(
        src=src,
        dst=dst,
        action="$llm_eval",
        args=[],
        guard=guard,
        update=update,
        llm_eval_def=llm_eval_def,
    )


def _parse_foreach_v2(
    src: str, dst: str, t: dict, guard: str | None,
    extra_update: dict[str, str], plan_name: str
) -> TransitionDef:
    """Parse a foreach transition."""
    fe = t["foreach"]

    foreach_def = ForeachDef(
        elem_var=fe["var"],
        list_expr=fe["in"],
        elem_guard=fe.get("when"),
        action=fe["call"],
        args=_normalize_args(fe.get("args", [])),
        result_var=fe["results"],
    )

    return TransitionDef(
        src=src,
        dst=dst,
        action="$foreach",
        args=[],
        guard=guard,
        update=extra_update,
        foreach_def=foreach_def,
    )


def _is_float_literal(s: str) -> bool:
    """Check if a string represents a float literal (e.g. '3.14', '-0.5')."""
    try:
        float(s)
        return "." in s or "e" in s.lower()
    except ValueError:
        return False


def _normalize_args(args: list) -> list[dict[str, Any]]:
    """Convert v2 args (DSL strings) to v1 arg format."""
    result = []
    for arg in args:
        if isinstance(arg, dict):
            # Already in v1 format
            result.append(arg)
        elif isinstance(arg, str):
            # DSL expression string
            arg = arg.strip()
            if arg.startswith("'") and arg.endswith("'"):
                # String literal
                result.append({"literal": arg[1:-1]})
            elif arg.isdigit() or (arg.startswith("-") and arg[1:].isdigit()):
                # Integer literal
                result.append({"literal": int(arg)})
            elif _is_float_literal(arg):
                # Float literal
                result.append({"literal": float(arg)})
            elif arg in ("true", "false"):
                # Boolean literal
                result.append({"literal": arg == "true"})
            elif "." in arg and not any(c in arg for c in "()[]+-*/<>=!"):
                # Could be field access like "user.id" - treat as expression
                result.append({"var": arg})
            else:
                # Variable reference or expression
                result.append({"var": arg})
        else:
            # Literal value
            result.append({"literal": arg})
    return result


def _normalize_update(update: dict[str, str]) -> dict[str, str]:
    """Normalize update dict, converting $result to $__result__."""
    result = {}
    for k, v in update.items():
        if isinstance(v, str):
            v = v.replace("$result", "$__result__")
        result[k] = str(v)
    return result
