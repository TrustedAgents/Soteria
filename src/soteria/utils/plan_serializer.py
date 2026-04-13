"""JSON ↔ PlanDef ↔ DSL text serialization.

Two public functions:
  json_to_plan_defs(raw)   — JSON string/dict → dict[str, PlanDef]
  plandef_to_dsl(plans)    — dict[str, PlanDef] → multi-plan DSL text string

The DSL text produced by plandef_to_dsl() is accepted by parse_plans() without
modification, so the full pipeline is:

    LLM → JSON string
      → json_to_plan_defs()  (structural JSON parsing)
      → validate_plan_expressions()  (early expression check)
      → plandef_to_dsl()  (deterministic DSL text generation)
      → parse_plans()  (existing pipeline, unchanged)
      → compile_plans()  (existing pipeline, unchanged)
"""
from __future__ import annotations

import json
from typing import Any

from soteria.utils.schemas import (
    ForeachDef, LLMEvalDef, LLMEvalOutputDef,
    PlanDef, SubPlanCallDef, TransitionDef,
)

# ---------------------------------------------------------------------------
# JSON → PlanDef
# ---------------------------------------------------------------------------

def json_to_plan_defs(raw: str | dict) -> dict[str, PlanDef]:
    """Parse a JSON string or dict into a dict of PlanDef objects.

    Accepts three shapes:
      {"plans": [...]}        — preferred multi-plan wrapper
      [plan_dict, ...]        — bare list
      plan_dict               — single plan dict
    """
    if isinstance(raw, str):
        raw = raw.strip()
        # Strip markdown fences the LLM may wrap around JSON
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
            f"Expected JSON with a 'plans' key (list of plan objects), "
            f"a list of plan objects, or a single plan object. Got: {type(data).__name__}. "
            f"Top-level keys: {list(data.keys()) if isinstance(data, dict) else 'N/A'}"
        )

    if not isinstance(plan_list, list):
        raise ValueError(f"'plans' must be a JSON array; got {type(plan_list).__name__}")

    plans: dict[str, PlanDef] = {}
    for i, pd in enumerate(plan_list):
        if not isinstance(pd, dict):
            raise ValueError(f"plans[{i}] must be a JSON object; got {type(pd).__name__}")
        pdef = _parse_plan_dict(pd)
        if pdef.name in plans:
            raise ValueError(f"Duplicate plan name: '{pdef.name}'")
        plans[pdef.name] = pdef

    return plans


def _parse_plan_dict(d: dict) -> PlanDef:
    name = d.get("name")
    if not name:
        raise ValueError(f"Plan object missing required 'name' field: {d}")

    input_names: list[str] = d.get("input_names", [])
    variables: dict[str, str] = d.get("variables", {})
    initial_ctx: dict[str, Any] = d.get("initial_ctx", {})
    outputs: dict[str, str] = d.get("outputs", {})
    uses: list[str] = d.get("uses", [])
    requires: list[str] = d.get("requires", [])
    ensures: list[str] = d.get("ensures", [])
    accepting: list[str] = d.get("accepting", [])
    halting: list[str] = d.get("halting", [])
    states: list[str] = d.get("states", [])
    transitions_data: list[dict] = d.get("transitions", [])

    transitions = [_parse_transition_dict(t, name, i) for i, t in enumerate(transitions_data)]

    # If states not provided, infer ordering from transitions + terminal declarations
    if not states:
        seen: list[str] = []
        seen_set: set[str] = set()

        def _add(s: str) -> None:
            if s and s not in seen_set:
                seen.append(s)
                seen_set.add(s)

        for t in transitions:
            _add(t.src)
        for t in transitions:
            _add(t.dst)
        for s in accepting + halting:
            _add(s)
        states = seen

    return PlanDef(
        name=name,
        states=states,
        initial_state=states[0] if states else "",
        accepting=accepting,
        halting=halting,
        variables=variables,
        transitions=transitions,
        initial_ctx={k: str(v) for k, v in initial_ctx.items()},
        input_names=input_names,
        requires=requires,
        ensures=ensures,
        uses=uses,
        outputs=outputs,
    )


def _parse_transition_dict(d: dict, plan_name: str, idx: int) -> TransitionDef:
    src = d.get("src")
    dst = d.get("dst")
    if not src:
        raise ValueError(f"Plan '{plan_name}' transition[{idx}] missing 'src'")
    if not dst:
        raise ValueError(f"Plan '{plan_name}' transition[{idx}] missing 'dst'")

    action: str = d.get("action", "noop")
    args: list[dict] = d.get("args", [])
    guard: str | None = d.get("guard") or None
    update: dict[str, str] = {k: str(v) for k, v in d.get("update", {}).items()}
    invoke_outcome: str | None = d.get("invoke_outcome")
    invoke_output_bindings: list[str] | None = d.get("invoke_output_bindings")

    sub_plan_call: SubPlanCallDef | None = None
    if d.get("sub_plan_call"):
        sp = d["sub_plan_call"]
        sub_plan_call = SubPlanCallDef(
            plan_name=sp["plan_name"],
            args=sp.get("args", []),
        )

    llm_eval_def: LLMEvalDef | None = None
    if d.get("llm_eval_def"):
        ld = d["llm_eval_def"]
        raw_outputs = ld.get("outputs", [])
        if not isinstance(raw_outputs, list):
            raise ValueError(
                f"Plan '{plan_name}' transition[{idx}] llm_eval_def.outputs must be a list"
            )
        le_outputs = [
            LLMEvalOutputDef(name=o["name"], type=o["type"])
            for o in raw_outputs
        ]
        llm_eval_def = LLMEvalDef(
            outputs=le_outputs,
            args=ld.get("args", []),
            ensures=ld.get("ensures", "true"),
            hint=ld.get("hint"),
            retries=int(ld.get("retries", 3)),
            model=ld.get("model"),
        )

    foreach_def: ForeachDef | None = None
    if d.get("foreach_def"):
        fd = d["foreach_def"]
        foreach_def = ForeachDef(
            elem_var=fd["elem_var"],
            list_expr=fd["list_expr"],
            elem_guard=fd.get("elem_guard") or None,
            action=fd["action"],
            args=fd.get("args", []),
            result_var=fd["result_var"],
        )

    return TransitionDef(
        src=src,
        dst=dst,
        action=action,
        args=args,
        guard=guard,
        update=update,
        sub_plan_call=sub_plan_call,
        invoke_outcome=invoke_outcome,
        invoke_output_bindings=invoke_output_bindings,
        llm_eval_def=llm_eval_def,
        foreach_def=foreach_def,
    )


# ---------------------------------------------------------------------------
# PlanDef → DSL text
# ---------------------------------------------------------------------------

def plandef_to_dsl(plans: dict[str, PlanDef]) -> str:
    """Serialize a dict of PlanDef objects to a multi-plan DSL string.

    The output is accepted by parse_plans() without modification.
    Plans are emitted in the order they appear in the dict.
    """
    return "\n\n".join(_serialize_plan(pdef) for pdef in plans.values())


def _serialize_arg(arg: Any) -> str:
    """Serialize a transition argument to its DSL string form."""
    if isinstance(arg, dict):
        if "var" in arg:
            return str(arg["var"])
        if "literal" in arg:
            val = arg["literal"]
            if isinstance(val, str):
                # Single-quote string literals; escape inner single quotes
                escaped = val.replace("'", "\\'")
                return f"'{escaped}'"
            if isinstance(val, bool):
                return "true" if val else "false"
            return str(val)
    # Plain string — treat as a variable name or expression
    return str(arg)


def _serialize_plan(plan_def: PlanDef) -> str:
    I1 = "    "    # one indent level (plan body)
    I2 = "        "  # two indent levels (block body)

    input_set = set(plan_def.input_names)
    output_set = set(plan_def.outputs.keys())
    terminal_set = set(plan_def.accepting) | set(plan_def.halting)

    lines: list[str] = [f"plan {plan_def.name} {{"]

    # --- inputs block ---
    if plan_def.input_names:
        lines.append(f"{I1}inputs {{")
        for vname in plan_def.input_names:
            vtype = plan_def.variables.get(vname, "str")
            if vname in plan_def.initial_ctx:
                val_str = str(plan_def.initial_ctx[vname])
                lines.append(f"{I2}{vname}: {vtype} = {val_str}")
            else:
                lines.append(f"{I2}{vname}: {vtype}")
        lines.append(f"{I1}}}")

    # --- vars block (non-input, non-output) ---
    var_vars = [
        (vname, vtype)
        for vname, vtype in plan_def.variables.items()
        if vname not in input_set and vname not in output_set
    ]
    if var_vars:
        lines.append(f"{I1}vars {{")
        for vname, vtype in var_vars:
            lines.append(f"{I2}{vname}: {vtype}")
        lines.append(f"{I1}}}")

    # --- outputs block ---
    if plan_def.outputs:
        lines.append(f"{I1}outputs {{")
        for vname, vtype in plan_def.outputs.items():
            lines.append(f"{I2}{vname}: {vtype}")
        lines.append(f"{I1}}}")

    # --- uses line ---
    if plan_def.uses:
        lines.append(f"{I1}uses {', '.join(plan_def.uses)}")

    # --- requires block ---
    if plan_def.requires:
        lines.append(f"{I1}requires {{")
        for req in plan_def.requires:
            lines.append(f"{I2}{req}")
        lines.append(f"{I1}}}")

    # --- ensures block ---
    if plan_def.ensures:
        lines.append(f"{I1}ensures {{")
        for ens in plan_def.ensures:
            lines.append(f"{I2}{ens}")
        lines.append(f"{I1}}}")

    # --- state blocks ---
    # Validate that all transition src/dst states are declared
    declared = set(plan_def.states)
    for tdef in plan_def.transitions:
        for role, sname in [("src", tdef.src), ("dst", tdef.dst)]:
            if sname and sname not in declared:
                raise ValueError(
                    f"Plan '{plan_def.name}': transition {tdef.src} -> {tdef.dst} "
                    f"references {role} state '{sname}' which is not in the "
                    f"declared states list {plan_def.states}"
                )

    # Group transitions by src state
    state_tdefs: dict[str, list[TransitionDef]] = {s: [] for s in plan_def.states}
    for tdef in plan_def.transitions:
        state_tdefs[tdef.src].append(tdef)

    for state_name in plan_def.states:
        tdefs = state_tdefs.get(state_name, [])
        # Skip terminal states that have no outgoing transitions
        if state_name in terminal_set and not tdefs:
            continue
        lines.extend(_serialize_state_block(state_name, tdefs, I1, I2))

    # --- terminal declarations ---
    for s in plan_def.accepting:
        lines.append(f"{I1}accepting {s}")
    for s in plan_def.halting:
        lines.append(f"{I1}halting {s}")

    lines.append("}")
    return "\n".join(lines)


def _serialize_state_block(
    state_name: str,
    tdefs: list[TransitionDef],
    I1: str,
    I2: str,
) -> list[str]:
    """Return lines for a complete ``state_name { ... }`` block."""
    I3 = I2 + "    "
    lines: list[str] = [f"{I1}{state_name} {{"]

    emitted_invoke_keys: set[tuple] = set()

    for tdef in tdefs:
        # ---- invoke with outcome branches ----
        if tdef.sub_plan_call is not None and tdef.invoke_outcome is not None:
            key = (tdef.sub_plan_call.plan_name, tdef.guard)
            if key in emitted_invoke_keys:
                continue
            emitted_invoke_keys.add(key)

            branches = [
                t for t in tdefs
                if t.sub_plan_call is not None
                and t.sub_plan_call.plan_name == tdef.sub_plan_call.plan_name
                and t.guard == tdef.guard
                and t.invoke_outcome is not None
            ]
            lines.extend(_serialize_invoke_arm(tdef.sub_plan_call, tdef.guard, branches, I1, I2, I3))

        # ---- llm_eval ----
        elif tdef.action == "$llm_eval" and tdef.llm_eval_def is not None:
            body = _serialize_llm_eval_body(tdef, I3)
            lines.extend(_wrap_arm(tdef.guard, body, I2, I3))

        # ---- foreach ----
        elif tdef.action == "$foreach" and tdef.foreach_def is not None:
            body = _serialize_foreach_body(tdef, I3)
            lines.extend(_wrap_arm(tdef.guard, body, I2, I3))

        # ---- simple call / noop ----
        else:
            body = _serialize_simple_body(tdef)
            lines.extend(_wrap_arm(tdef.guard, body, I2, I3))

    lines.append(f"{I1}}}")
    return lines


def _wrap_arm(guard: str | None, body_lines: list[str], I2: str, I3: str) -> list[str]:
    """Wrap body_lines in a guarded arm ``guard => { ... }`` or unconditional ``{ ... }``."""
    if guard:
        header = f"{I2}{guard} => {{"
    else:
        header = f"{I2}{{"
    indented_body = [f"{I3}{line}" for line in body_lines]
    return [header] + indented_body + [f"{I2}}}"]


def _serialize_simple_body(tdef: TransitionDef) -> list[str]:
    """Lines for a simple call or noop transition body (without outer braces)."""
    lines: list[str] = []
    action = tdef.action or ""
    # Emit call only for real tool actions (not noop, not special actions)
    if action and action not in ("noop",) and not action.startswith("$") and not action.startswith("__invoke__"):
        args_str = ", ".join(_serialize_arg(a) for a in tdef.args)
        lines.append(f"call {action}({args_str})")
    for var_name, expr_str in tdef.update.items():
        lines.append(f"{var_name} = {expr_str}")
    lines.append(f"goto {tdef.dst}")
    return lines


def _serialize_invoke_arm(
    sub_plan_call: SubPlanCallDef,
    guard: str | None,
    branches: list[TransitionDef],
    I1: str,
    I2: str,
    I3: str,
) -> list[str]:
    """Lines for an ``invoke plan(args) { accepted => ... halted => ... }`` block."""
    args_str = ", ".join(_serialize_arg(a) for a in sub_plan_call.args)

    # Guarded invoke → wrap in a guarded arm body; no guard → emit at state level
    if guard:
        outer_open = f"{I2}{guard} => {{"
        invoke_indent = I3
        outer_close = f"{I2}}}"
    else:
        outer_open = None
        invoke_indent = I2
        outer_close = None

    lines: list[str] = []
    if outer_open:
        lines.append(outer_open)

    lines.append(f"{invoke_indent}invoke {sub_plan_call.plan_name}({args_str}) {{")

    for branch in branches:
        if branch.invoke_outcome == "accepted":
            bindings = branch.invoke_output_bindings or []
            bindings_str = ", ".join(bindings)
            lines.append(f"{invoke_indent}    accepted({bindings_str}) => {{")
        else:
            lines.append(f"{invoke_indent}    halted => {{")

        for var_name, expr_str in branch.update.items():
            lines.append(f"{invoke_indent}        {var_name} = {expr_str}")
        lines.append(f"{invoke_indent}        goto {branch.dst}")
        lines.append(f"{invoke_indent}    }}")

    lines.append(f"{invoke_indent}}}")

    if outer_close:
        lines.append(outer_close)

    return lines


def _serialize_llm_eval_body(tdef: TransitionDef, I3: str) -> list[str]:
    """Lines for an llm_eval transition body (without outer arm braces)."""
    ld = tdef.llm_eval_def

    # Output declaration
    if len(ld.outputs) == 1:
        out = ld.outputs[0]
        out_str = f"{out.name}: {out.type}"
    else:
        out_str = "(" + ", ".join(f"{o.name}: {o.type}" for o in ld.outputs) + ")"

    args_str = ", ".join(ld.args)
    lines = [f"llm_eval {out_str} = infer({args_str})"]

    if ld.hint:
        # Escape single quotes in hint text
        hint_escaped = ld.hint.replace("'", "\\'")
        lines.append(f"hint '{hint_escaped}'")

    lines.append("ensures {")
    lines.append(f"    {ld.ensures}")
    lines.append("}")

    if ld.retries != 3:
        lines.append(f"retries {ld.retries}")
    if ld.model:
        lines.append(f"model '{ld.model}'")

    # Extra updates: skip the implicit primary output assignments
    output_names = {o.name for o in ld.outputs}
    implicit_rhs = {"$__result__"} | {f"$__result__._f_{o.name}" for o in ld.outputs}
    for var_name, expr_str in tdef.update.items():
        if var_name in output_names and expr_str in implicit_rhs:
            continue  # implicit from the declaration
        lines.append(f"{var_name} = {expr_str}")

    lines.append(f"goto {tdef.dst}")
    return lines


def _serialize_foreach_body(tdef: TransitionDef, I3: str) -> list[str]:
    """Lines for a foreach transition body (without outer arm braces)."""
    fd = tdef.foreach_def
    elem_guard_str = f" when {fd.elem_guard}" if fd.elem_guard else ""
    args_str = ", ".join(_serialize_arg(a) for a in fd.args)

    lines = [
        f"foreach {fd.elem_var} in {fd.list_expr}{elem_guard_str} {{",
        f"    call {fd.action}({args_str})",
        f"}}",
        f"{fd.result_var} = $__foreach_results__",
    ]

    for var_name, expr_str in tdef.update.items():
        lines.append(f"{var_name} = {expr_str}")

    lines.append(f"goto {tdef.dst}")
    return lines
