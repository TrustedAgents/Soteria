"""
Anchor MCP Server — Plan verification and guarded execution.

Exposes tools for:
  Phase 1 (Setup): upload_policy, register_tool, submit_specs, submit_contracts,
                    submit_intervention_policy, review_setup
  Phase 2 (Plan):  submit_plan, verify_plan, approve_plan
  Phase 3 (Exec):  start_execution, invoke, get_execution_status
"""

from __future__ import annotations

import json
from typing import Any

from fastmcp import FastMCP

from anchor.api.agent import ToolRegistry
from anchor.plan.annotation import (
    Ann,
    Approved,
    Auto,
    Custom,
    Human,
    Judge,
    Rejected,
    approve,
)
from anchor.plan.plan import Plan
from anchor.plan.transition import ActionContract, Var, Val, resolve_args
from anchor.system import (
    PGAS,
    Halt,
    PlanID,
    Rule,
    SystemConfig,
    TraceEvent,
    _apply_update,
    _check_post,
)
from anchor.verify.progress import (
    guard_feasible,
    precondition_feasible,
    structurally_reach,
)

from .expr_parser import parse_expr, type_str_to_sort
from .plan_builder import build_plan, compile_contract
from .schemas import (
    ContractDef,
    InterventionRule,
    ParamDef,
    PlanDef,
    SpecDef,
    ToolDef,
    TransitionDef,
    VerificationResult,
)
from .state import SessionState

# ---------------------------------------------------------------------------
# Server and state
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="Anchor",
    instructions=(
        "Anchor MCP server for plan-guarded agentic systems. "
        "Use the tools to: (1) register tools and policies, "
        "(2) submit and verify a plan, (3) execute actions under plan guardrails."
    ),
)

_state = SessionState()

_CONTRACT_DOCSTRING = """
Supported datatypes: int, float, bool, str, string, real, array_int, array_string, array_real, array_bool, dict_int, dict_string, dict_real, dict_bool.
    Note that arrays are int-indexed and dicts are string-keyed.

    Grammar of contracts:
        expr  ::= or_expr
        or_expr  ::= and_expr ("OR" and_expr)*
        and_expr ::= not_expr ("AND" not_expr)*
        not_expr ::= "NOT" not_expr | cmp_expr
        cmp_expr ::= add_expr ((">" | "<" | ">=" | "<=" | "==" | "!=") add_expr)?
        add_expr ::= mul_expr (("+" | "-") mul_expr)*
        mul_expr ::= atom (("*" | "/" | "%") atom)*
        atom     ::= "(" expr ")" | call | literal | variable
        call     ::= "select" "(" expr "," expr ")"
        literal  ::= INTEGER | FLOAT | STRING | "true" | "false"
        variable ::= "$result" | IDENTIFIER
"""


def _get_state() -> SessionState:
    return _state


def _reset_state() -> None:
    global _state
    _state = SessionState()


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1: Setup
# ═══════════════════════════════════════════════════════════════════════════


@mcp.tool
def upload_policy(name: str, filepath: str) -> str:
    """Upload a policy document for specification extraction.

    Parameters
    ----------
    name : str
        A short identifier for this policy document.
    filepath : str
        The path to the policy document file.
    """
    state = _get_state()
    with open(filepath, "r") as f:
        content = f.read()
    state.policy_docs[name] = content
    return f"Policy document '{name}' uploaded ({len(content)} chars). {len(state.policy_docs)} total docs."


@mcp.tool
def register_tool(
    name: str,
    description: str,
    parameters: list[dict[str, str]] | None = None,
    contract: dict[str, Any] | None = None,
    intervention: str = "auto",
) -> str:
    """Register a tool (action) that the agent can invoke during plan execution.
    If the tool is not annotated with types and contract, try your best to infer them from the tool's docstring or usage examples in the policy document. The contract is used for verifying the plan and enforcing guardrails during execution.
    Supported datatypes: int, float, bool, str, string, real, array_int, array_string, array_real, array_bool, dict_int, dict_string, dict_real, dict_bool.
    Note that arrays are int-indexed and dicts are string-keyed.

    Grammar of contracts:
        expr  ::= or_expr
        or_expr  ::= and_expr ("OR" and_expr)*
        and_expr ::= not_expr ("AND" not_expr)*
        not_expr ::= "NOT" not_expr | cmp_expr
        cmp_expr ::= add_expr ((">" | "<" | ">=" | "<=" | "==" | "!=") add_expr)?
        add_expr ::= mul_expr (("+" | "-") mul_expr)*
        mul_expr ::= atom (("*" | "/" | "%") atom)*
        atom     ::= "(" expr ")" | call | literal | variable
        call     ::= "select" "(" expr "," expr ")"
        literal  ::= INTEGER | FLOAT | STRING | "true" | "false"
        variable ::= "$result" | IDENTIFIER
    where $result is reserved for the tool outputs.
    
    Parameters
    ----------
    name : str
        Tool name (must match action names used in the plan).
    description : str
        What the tool does.
    parameters : list[dict] | None
        Parameter definitions: [{"name": "x", "type": "int", "description": "..."}].
    contract : dict | None
        Optional contract: {{"params": [{{"name": "x", "type": "int"}}],
        "result_type": "int", "pre": "x > 0", "post": "$result >= x"}}.
        Pre/post are DSL expression strings.
    intervention : str
        Intervention policy: "auto", "human", or "judge".
    """
    state = _get_state()

    param_defs = []
    if parameters:
        for p in parameters:
            param_defs.append(ParamDef(
                name=p["name"],
                type=p.get("type", "int"),
                description=p.get("description", ""),
            ))

    contract_def = None
    contract_source = None
    if contract:
        c_params = [
            ParamDef(name=cp["name"], type=cp["type"])
            for cp in contract.get("params", [])
        ]
        contract_def = ContractDef(
            params=c_params,
            result_type=contract.get("result_type", "int"),
            pre=contract.get("pre"),
            post=contract.get("post"),
        )
        contract_source = "explicit"

    tool_def = ToolDef(
        name=name,
        description=description,
        parameters=param_defs,
        contract_def=contract_def,
        intervention=intervention,
        contract_source=contract_source,
    )
    state.tools[name] = tool_def

    # Compile contract if provided
    if contract_def is not None:
        state.contracts[name] = compile_contract(name, contract_def)

    return f"Tool '{name}' registered (intervention={intervention}, contract={'yes' if contract_def else 'none'})."


@mcp.tool
def submit_specs(specs: list[dict[str, str]]) -> str:
    """Submit extracted specifications from policy documents.

    Parameters
    ----------
    specs : list[dict]
        Each spec: {"description": "...", "type": "constraint"|"approval_required"|"data_flow"|"ordering",
        "applies_to": "tool_name" (optional)}.
    """
    state = _get_state()
    for s in specs:
        state.specs.append(SpecDef(
            description=s["description"],
            type=s["type"],
            applies_to=s.get("applies_to"),
        ))
    return f"{len(specs)} specs submitted. {len(state.specs)} total."


@mcp.tool
def submit_contracts(contracts: list[dict[str, Any]]) -> str:
    """Submit or update action contracts for registered tools.
    Supported datatypes: int, float, bool, str, string, real, array_int, array_string, array_real, array_bool, dict_int, dict_string, dict_real, dict_bool.
    Note that arrays are int-indexed and dicts are string-keyed.

    Grammar of contracts:
        expr  ::= or_expr
        or_expr  ::= and_expr ("OR" and_expr)*
        and_expr ::= not_expr ("AND" not_expr)*
        not_expr ::= "NOT" not_expr | cmp_expr
        cmp_expr ::= add_expr ((">" | "<" | ">=" | "<=" | "==" | "!=") add_expr)?
        add_expr ::= mul_expr (("+" | "-") mul_expr)*
        mul_expr ::= atom (("*" | "/" | "%") atom)*
        atom     ::= "(" expr ")" | call | literal | variable
        call     ::= "select" "(" expr "," expr ")"
        literal  ::= INTEGER | FLOAT | STRING | "true" | "false"
        variable ::= "$result" | IDENTIFIER
    where $result is reserved for the tool outputs.

    Parameters
    ----------
    contracts : list[dict]
        Each: {"action": "name", "params": [{"name": "x", "type": "int"}],
        "result_type": "int", "pre": "x > 0", "post": "$result > x"}.
    """
    state = _get_state()
    for c in contracts:
        action = c["action"]
        c_params = [
            ParamDef(name=cp["name"], type=cp["type"])
            for cp in c.get("params", [])
        ]
        cdef = ContractDef(
            params=c_params,
            result_type=c.get("result_type", "int"),
            pre=c.get("pre"),
            post=c.get("post"),
        )
        compiled = compile_contract(action, cdef)
        state.contracts[action] = compiled

        # Update tool def if it exists
        if action in state.tools:
            state.tools[action].contract_def = cdef
            state.tools[action].contract_source = "explicit"

    return f"{len(contracts)} contracts submitted. {len(state.contracts)} total."


@mcp.tool
def submit_intervention_policy(rules: list[dict[str, str]]) -> str:
    """Submit intervention policy rules for actions.

    Parameters
    ----------
    rules : list[dict]
        Each: {"action": "name", "policy": "auto"|"human"|"judge",
        "condition": "optional DSL expression over input values (see action contracts)"}.
    """
    state = _get_state()
    for r in rules:
        state.intervention_rules.append(InterventionRule(
            action=r["action"],
            policy=r["policy"],
            condition=r.get("condition"),
        ))
        # Also update the tool def
        if r["action"] in state.tools:
            state.tools[r["action"]].intervention = r["policy"]
    return f"{len(rules)} intervention rules submitted. {len(state.intervention_rules)} total."


@mcp.tool
def review_setup() -> str:
    """Review the current setup: registered tools, contracts, intervention policies, and specs."""
    state = _get_state()
    lines: list[str] = []

    lines.append("=== REGISTERED TOOLS ===")
    if not state.tools:
        lines.append("  (none)")
    for name, t in state.tools.items():
        lines.append(f"  {name}: {t.description}")
        for p in t.parameters:
            lines.append(f"    param: {p.name} ({p.type}) — {p.description}")
        lines.append(f"    intervention: {t.intervention}")
        if t.contract_def:
            lines.append(f"    pre:  {t.contract_def.pre or '(none)'}")
            lines.append(f"    post: {t.contract_def.post or '(none)'}")
        else:
            lines.append("    contract: (none)")

    lines.append("\n=== CONTRACTS ===")
    if not state.contracts:
        lines.append("  (none)")
    for name in state.contracts:
        c = state.contracts[name]
        lines.append(f"  {name}: params={len(c.params)}, pre={c.pre}, post={c.post}")

    lines.append("\n=== INTERVENTION RULES ===")
    if not state.intervention_rules:
        lines.append("  (none)")
    for r in state.intervention_rules:
        lines.append(f"  {r.action}: {r.policy}" + (f" (when {r.condition})" if r.condition else ""))

    lines.append("\n=== SPECS ===")
    if not state.specs:
        lines.append("  (none)")
    for s in state.specs:
        lines.append(f"  [{s.type}] {s.description}" + (f" (→ {s.applies_to})" if s.applies_to else ""))

    lines.append("\n=== POLICY DOCUMENTS ===")
    if not state.policy_docs:
        lines.append("  (none)")
    for name in state.policy_docs:
        lines.append(f"  {name} ({len(state.policy_docs[name])} chars)")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# Phase 2: Planning
# ═══════════════════════════════════════════════════════════════════════════


@mcp.tool
def submit_plan(plan_json: dict[str, Any]) -> str:
    """Submit a plan as JSON for verification.

    The plan JSON should have:
    - states: list of state labels
    - initial_state: the starting state
    - accepting: list of accepting (final) state labels
    - variables: dict mapping variable names to type strings
    - transitions: list of transition objects
    - input_constraints: dict mapping variable names to DSL expression strings

    Each transition: {src, dst, action, args: [{var: "x"} | {literal: v}],
    guard?: "DSL expr", update?: {var_name: "$result" | "DSL expr"}}
    """
    state = _get_state()
    state.reset_plan()

    # Parse plan JSON into PlanDef
    transitions = []
    for t in plan_json.get("transitions", []):
        transitions.append(TransitionDef(
            src=t["src"],
            dst=t["dst"],
            action=t["action"],
            args=t.get("args", []),
            guard=t.get("guard"),
            update=t.get("update", {}),
        ))

    plan_def = PlanDef(
        states=plan_json["states"],
        initial_state=plan_json["initial_state"],
        accepting=plan_json["accepting"],
        variables=plan_json.get("variables", {}),
        transitions=transitions,
        input_constraints=plan_json.get("input_constraints", {}),
    )

    # Build the Anchor Plan
    plan = build_plan(plan_def, state.tools, state.contracts)
    state.plan = plan

    # Summary
    lines = [
        "Plan submitted successfully.",
        f"  States: {plan_json['states']}",
        f"  Initial: {plan_json['initial_state']}",
        f"  Accepting: {plan_json['accepting']}",
        f"  Variables: {list(plan_json.get('variables', {}).keys())}",
        f"  Transitions: {len(transitions)}",
        f"  Actions: {plan.actions}",
        f"  Contracts: {list(plan.contracts.keys())}",
    ]
    return "\n".join(lines)


@mcp.tool
def verify_plan() -> str:
    """Run well-formedness checks on the submitted plan.

    Checks:
    1. Structural reachability: every reachable state can reach an accepting state
    2. Guard feasibility: at non-accepting states, some outgoing guard is satisfiable
    3. Precondition validity: guards imply action preconditions
    """
    state = _get_state()
    if state.plan is None:
        return "ERROR: No plan submitted. Call submit_plan first."

    plan = state.plan

    # Populate value summaries for symbolic analysis
    plan.populate_value_summaries()

    # Run checks
    sr = structurally_reach(plan)
    gf_ok, gf_msg = guard_feasible(plan)
    pf_ok, pf_msg = precondition_feasible(plan)

    result = VerificationResult(
        structural_reach=sr,
        guard_feasible=gf_ok,
        guard_feasible_msg=gf_msg,
        precondition_feasible=pf_ok,
        precondition_feasible_msg=pf_msg,
    )
    state.verification = result

    lines = [
        "=== VERIFICATION RESULTS ===",
        f"  Structural reachability: {'PASS' if sr else 'FAIL'}",
        f"  Guard feasibility:       {'PASS' if gf_ok else 'FAIL'}",
    ]
    if not gf_ok:
        lines.append(f"    → {gf_msg}")
    lines.append(f"  Precondition validity:   {'PASS' if pf_ok else 'FAIL'}")
    if not pf_ok:
        lines.append(f"    → {pf_msg}")
    lines.append(f"\n  Overall: {'ALL PASSED' if result.all_passed else 'FAILED'}")
    return "\n".join(lines)


@mcp.tool
def approve_plan() -> str:
    """Approve the current plan for execution.

    Requires: plan submitted and verification passed.
    """
    state = _get_state()
    if state.plan is None:
        return "ERROR: No plan submitted."
    if state.verification is None:
        return "ERROR: Plan not verified. Call verify_plan first."
    if not state.verification.all_passed:
        return "ERROR: Verification failed. Fix the plan and resubmit."

    state.plan_approved = True
    return "Plan approved. You can now call start_execution to begin."


# ═══════════════════════════════════════════════════════════════════════════
# Phase 3: Execution
# ═══════════════════════════════════════════════════════════════════════════


def _build_policy(state: SessionState):
    """Build an InterventionPolicy from the session's intervention rules."""
    # Index rules by action
    rule_map: dict[str, str] = {}
    for r in state.intervention_rules:
        rule_map[r.action] = r.policy
    # Also pull from tool defs
    for name, t in state.tools.items():
        if name not in rule_map:
            rule_map[name] = t.intervention

    def policy(label: str, action: str, args: tuple[Val, ...]) -> Ann:
        p = rule_map.get(action, "auto")
        if p == "human":
            return Human()
        if p == "judge":
            # Default judge is auto-approve; override with Custom in real usage
            return Auto()
        return Auto()

    return policy


@mcp.tool
def start_execution(task_prompt: str, user_context: dict[str, Any] | None = None) -> str:
    """Initialize guarded execution of the approved plan.

    Parameters
    ----------
    task_prompt : str
        The user's task description.
    user_context : dict | None
        Initial variable values (e.g., {"budget": 1000, "destination": "Paris"}).
    """
    state = _get_state()
    if not state.plan_approved:
        return "ERROR: Plan not approved. Call approve_plan first."

    plan = state.plan
    policy = _build_policy(state)

    # Register tool callables (if any)
    registry = state.registry

    # Build PGAS (parse_call is unused in MCP mode — invoke handles it)
    pgas = PGAS(
        plan=plan,
        policy=policy,
        parse_call=lambda output: None,
        eval_action=registry.eval_action,
        err_tool_call=lambda f, args, reason: f"Error({f}): {reason}",
        err_guard=lambda f, val: f"PostFail({f}): {val}",
        continue_prompt=lambda label, sigma: f"Continue from state {label}.",
    )
    state.pgas = pgas

    # Initialize config
    ctx = user_context or {}
    config = pgas.initial_config(
        agent=lambda x: x,  # unused in MCP mode
        user_context=ctx,
        user_prompt=task_prompt,
    )
    state.config = config

    label = config.plan_id.label
    outgoing = plan.transitions_from(label)
    available = sorted({t.action for t in outgoing})

    lines = [
        "Execution started.",
        f"  Current state: {label}",
        f"  Context: {config.plan_id.context}",
        f"  Available actions: {available}",
        f"  Accepting states: {plan.accepting}",
        "",
        "Use the 'invoke' tool to execute actions.",
    ]
    return "\n".join(lines)


@mcp.tool
def invoke(action: str, args: list[Any] | None = None) -> str:
    """Execute an action under plan guardrails.

    The action must be enabled at the current plan state: matching transition,
    satisfied guard, and valid precondition. After execution, the postcondition
    is checked and the plan state advances.

    Parameters
    ----------
    action : str
        The action (tool) name to invoke.
    args : list | None
        Arguments for the action. String args matching context variable names
        are resolved to their values.
    """
    state = _get_state()
    if state.pgas is None or state.config is None:
        return "ERROR: Execution not started. Call start_execution first."

    pgas = state.pgas
    plan = pgas.plan
    config = state.config
    label = config.plan_id.label
    sigma = config.plan_id.context

    # Check if already in accepting state
    if label in plan.accepting:
        return f"DONE: Already in accepting state '{label}'. Execution complete."

    # Resolve args: strings matching context vars → Var, else literal
    raw_args = args or []
    v_bar: tuple[Var | Val, ...] = tuple(
        Var(a) if isinstance(a, str) and a in sigma else a
        for a in raw_args
    )

    # Check enabled transitions
    enabled = pgas.enabled(label, sigma, action, v_bar)
    if isinstance(enabled, str):
        # Guardrail: action not enabled
        outgoing = plan.transitions_from(label)
        available = sorted({t.action for t in outgoing})
        return (
            f"GUARDRAIL: {enabled}\n"
            f"Current state: {label}\n"
            f"Available actions: {available}"
        )

    # Pick the first enabled transition
    tau, V_bar = enabled[0]

    # Approval
    ann = pgas.policy(label, action, V_bar)
    approval = approve(ann, action, V_bar)
    if isinstance(approval, Rejected):
        config.trace.append(TraceEvent(
            rule=Rule.CALL_REJECTED, src_label=label,
            action=action, args=V_bar, error=approval.reason,
        ))
        return f"REJECTED: {approval.reason}"

    # Execute
    result, error = pgas.eval_action(action, V_bar)
    if error is not None:
        config.trace.append(TraceEvent(
            rule=Rule.EXEC_FAIL, src_label=label,
            action=action, args=V_bar, error=error,
        ))
        return f"EXEC_ERROR: {error}"

    # Check postcondition
    contract = plan.contracts.get(action)
    if contract is not None and not _check_post(contract, V_bar, result):
        config.trace.append(TraceEvent(
            rule=Rule.POST_FAIL, src_label=label,
            action=action, args=V_bar, result=result,
        ))
        return (
            f"HALT: Postcondition violated for action '{action}' "
            f"with args={V_bar}, result={result}"
        )

    # Success: advance state
    new_sigma = _apply_update(sigma, tau.update, contract, V_bar, result)
    config.plan_id = PlanID(
        label=tau.dst, context=new_sigma, pending=None,
    )
    config.trace.append(TraceEvent(
        rule=Rule.CALL, src_label=label, dst_label=tau.dst,
        action=action, args=V_bar, result=result,
    ))

    # Report next state info
    new_label = tau.dst
    next_outgoing = plan.transitions_from(new_label)
    available = sorted({t.action for t in next_outgoing})
    is_accepting = new_label in plan.accepting

    lines = [
        f"OK: {result}",
        f"  Transitioned: {label} → {new_label}",
        f"  Context: {new_sigma}",
    ]
    if is_accepting:
        lines.append(f"  Status: ACCEPTING STATE — execution complete.")
    else:
        lines.append(f"  Available actions: {available}")

    return "\n".join(lines)


@mcp.tool
def get_execution_status() -> str:
    """Get the current execution status: plan state, context, trace, and available actions."""
    state = _get_state()
    if state.config is None:
        return "No active execution."

    config = state.config
    plan = state.pgas.plan
    label = config.plan_id.label
    sigma = config.plan_id.context
    is_accepting = label in plan.accepting

    outgoing = plan.transitions_from(label)
    available = sorted({t.action for t in outgoing})

    lines = [
        "=== EXECUTION STATUS ===",
        f"  Current state: {label}",
        f"  Accepting: {is_accepting}",
        f"  Context: {sigma}",
        f"  Available actions: {available}",
        f"  Trace ({len(config.trace)} events):",
    ]
    for i, event in enumerate(config.trace):
        e = f"    {i+1}. [{event.rule.value}] {event.src_label}"
        if event.dst_label:
            e += f" → {event.dst_label}"
        if event.action:
            e += f" action={event.action}"
        if event.result is not None:
            e += f" result={event.result}"
        if event.error:
            e += f" error={event.error}"
        lines.append(e)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Convenience: register a Python callable as a tool
# ---------------------------------------------------------------------------

@mcp.tool
def register_tool_callable(name: str, module_path: str, function_name: str) -> str:
    """Register a Python callable for a tool by importing it.

    Parameters
    ----------
    name : str
        The tool name (must match a previously registered tool).
    module_path : str
        Python module path (e.g., "myapp.tools").
    function_name : str
        Function name within the module.
    """
    import importlib
    state = _get_state()
    try:
        mod = importlib.import_module(module_path)
        fn = getattr(mod, function_name)
    except (ImportError, AttributeError) as e:
        return f"ERROR: Could not import {module_path}.{function_name}: {e}"

    state.registry.register(name, fn)
    if name in state.tools:
        state.tools[name].callable = fn
    return f"Callable registered for tool '{name}': {module_path}.{function_name}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def create_server() -> FastMCP:
    """Return the configured MCP server instance."""
    return mcp
