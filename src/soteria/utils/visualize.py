"""
Plan → Mermaid flowchart visualizer.

Produces a Mermaid flowchart string from a Plan object.
States are rendered as nodes (with value summaries), and
transitions as labeled edges (guard, action, args).
"""

from __future__ import annotations

import re

import z3

from soteria.plan.plan import Plan
from soteria.plan.transition import Transition, Var


def _esc(text: str) -> str:
    """Escape characters that break Mermaid label syntax."""
    text = text.replace('"', '#quot;')
    # Mermaid uses -- and --> as edge syntax; escape stray dashes/arrows
    text = text.replace("-->", "—→")
    return text


def _z3_str(expr: z3.ExprRef) -> str:
    """Compact string representation of a z3 expression."""
    return str(z3.simplify(expr))


def _state_id(label: str) -> str:
    """Convert a state label into a valid Mermaid node id."""
    return re.sub(r"[^a-zA-Z0-9_]", "_", label)


def _format_summary(state: dict[str, z3.ExprRef], show_auxiliary: bool) -> str:
    """Format a value summary as an HTML table for a node label."""
    from soteria import RESULT_VAR_NAME
    if not state:
        return ""
    rows = []
    for var, expr in state.items():
        if not show_auxiliary and var.startswith(RESULT_VAR_NAME):
            continue
        rows.append(
            f"<tr><td style='padding:4px 12px;white-space:nowrap;text-align:left;border-bottom:1px solid #ccc'>"
            f"<b>{_esc(var)}</b></td>"
            f"<td style='padding:4px 12px;white-space:nowrap;text-align:left;border-bottom:1px solid #ccc'>"
            f"{_esc(_z3_str(expr))}</td></tr>"
        )
    if not rows:
        return ""
    return f"<table style='min-width:300px;border-collapse:collapse'>{''.join(rows)}</table>"


def _format_args(t: Transition) -> str:
    """Format transition arguments as a compact string."""
    parts = []
    for arg in t.raw_args:
        if isinstance(arg, Var):
            parts.append(f"${arg.name}")
        else:
            parts.append(repr(arg))
    return ", ".join(parts)


def _z3_pretty(expr: z3.ExprRef) -> str:
    """Pretty-print a z3 boolean expression with mathematical symbols."""
    if z3.is_and(expr):
        return " ∧ ".join(_z3_pretty(expr.arg(i)) for i in range(expr.num_args()))
    if z3.is_or(expr):
        parts = " ∨ ".join(_z3_pretty(expr.arg(i)) for i in range(expr.num_args()))
        return f"({parts})" if expr.num_args() > 1 else parts
    if z3.is_not(expr):
        inner = _z3_pretty(expr.arg(0))
        return f"¬({inner})"
    if z3.is_implies(expr):
        left = _z3_pretty(expr.arg(0))
        right = _z3_pretty(expr.arg(1))
        return f"({left} ⇒ {right})"
    return str(expr)


def _format_guard(t: Transition) -> str:
    """Format a transition guard, returning '' for trivially-true guards."""
    g = z3.simplify(t.guard)
    if z3.is_true(g):
        return ""
    return _z3_pretty(g)


def plan_to_mermaid(plan: Plan, direction: str = "LR", show_auxiliary: bool = False) -> str:
    """Render a Plan as a Mermaid flowchart string.

    Parameters
    ----------
    plan : Plan
        The plan to visualize.
    direction : str
        Flowchart direction: "TD" (top-down), "LR" (left-right), etc.
    show_auxiliary : bool
        Whether to show auxiliary variables.

    Returns
    -------
    str
        Mermaid flowchart source text.
    """
    lines: list[str] = [f"flowchart {direction}"]

    # --- State nodes ---
    for label, state in plan.states.items():
        nid = _state_id(label)
        summary = _format_summary(state, show_auxiliary)

        # Determine node shape
        if label in plan.accepting:
            # Double-circle style: use stadium shape [[ ]]
            shape_l, shape_r = "([", "])"
        elif label in plan.halting:
            shape_l, shape_r = "{{", "}}"
        else:
            shape_l, shape_r = "[", "]"

        if summary:
            node_text = f"<b style='font-size:16px'>{_esc(label)}</b><hr>{_esc(summary)}"
        else:
            node_text = f"<b style='font-size:16px'>{_esc(label)}</b>"

        lines.append(f'    {nid}{shape_l}"{node_text}"{shape_r}')

    # Mark initial states with a bold style
    for label in plan.initial_states:
        nid = _state_id(label)
        lines.append(f"    style {nid} stroke-width:3px")

    # --- Transition edges ---
    # Each transition is rendered as an intermediate node (table) between src and dst.
    _TD = "padding:4px 10px;white-space:nowrap;text-align:left"
    _TH = f"{_TD};border-bottom:1px solid #999;font-weight:bold"

    for idx, t in enumerate(plan.transitions):
        src_id = _state_id(t.src)
        dst_id = _state_id(t.dst)
        tid = f"t{idx}"

        guard_str = _format_guard(t)
        args_str = _format_args(t)

        rows = []
        # Guard row (only if non-trivial)
        if guard_str:
            rows.append(
                f"<tr><td style='{_TH}'>guard</td>"
                f"<td style='{_TD};border-bottom:1px solid #999'>{_esc(guard_str)}</td></tr>"
            )
        # Action row
        rows.append(
            f"<tr><td style='{_TH}'>action</td>"
            f"<td style='{_TD};border-bottom:1px solid #999'>{_esc(t.action)}</td></tr>"
        )
        # Arguments row
        if args_str:
            rows.append(
                f"<tr><td style='{_TH}'>args</td>"
                f"<td style='{_TD};border-bottom:1px solid #999'>{_esc(args_str)}</td></tr>"
            )
        # Update rows
        if t.update:
            for var, expr in t.update.items():
                rows.append(
                    f"<tr><td style='{_TH}'>{_esc(var)} :=</td>"
                    f"<td style='{_TD};border-bottom:1px solid #999'>{_esc(_z3_str(expr))}</td></tr>"
                )

        table = f"<table style='border-collapse:collapse'>{''.join(rows)}</table>"
        lines.append(f'    {tid}["{table}"]')
        lines.append(f"    style {tid} fill:none,stroke:#888,stroke-dasharray:4")
        lines.append(f"    {src_id} --> {tid} --> {dst_id}")

    return "\n".join(lines)
