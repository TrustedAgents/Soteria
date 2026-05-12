"""PVSG Agent Loop — Partially-Verified, Spec-Guarded execution.

A fully decoupled agent loop that uses the plan as guidance (worklist)
rather than enforcing it as a strict FSM.  Runtime spec checking via
:class:`SpecGuard` prevents safety violations.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from loguru import logger

from soteria.plan import Plan
from soteria.verify.spec_guard import SpecGuard, SpecViolation
from soteria.verify.trace import TraceStep
from soteria.verify.verifier import PartialVerificationResult

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from soteria.api.executor import PVSGExecutor
    from soteria.verify.language.core import Spec
    from soteria.utils.registry import ToolRegistry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _guard_to_readable(guard) -> str | None:
    """Convert Z3 guard to readable string via AST traversal."""
    import z3
    if z3.is_true(guard):
        return None
    return _z3_to_readable(guard)


def _z3_to_readable(expr) -> str:
    import z3
    if z3.is_and(expr):
        return " and ".join(_z3_to_readable(c) for c in expr.children())
    if z3.is_or(expr):
        return " or ".join(_z3_to_readable(c) for c in expr.children())
    if z3.is_not(expr):
        return f"not ({_z3_to_readable(expr.children()[0])})"
    return str(expr)


# ---------------------------------------------------------------------------
# Worklist
# ---------------------------------------------------------------------------

@dataclass
class WorklistStep:
    id: str
    action: str
    state_label: str
    description: str
    guard: str | None
    status: Literal["TODO", "DONE", "SKIPPED"]
    step_type: Literal["tool", "foreach", "compute", "subgoal"] = "tool"
    branch_group: int | None = None
    branch_condition: str | None = None


@dataclass
class TaggedResult:
    """A tool result tagged with the input arguments that produced it."""
    value: Any
    action: str
    args_display: dict[str, str]

    def __str__(self) -> str:
        args_str = ", ".join(f"{k}={v}" for k, v in self.args_display.items())
        return f"[from {self.action}({args_str})]\n{self.value}"


def _values_match(a: Any, b: Any) -> bool:
    """Check if two values match, handling Pydantic↔dict cross-type comparison."""
    if a is b:
        return True
    try:
        if a == b:
            return True
    except Exception:
        pass
    # Cross-type: one is a Pydantic model, the other is a dict
    if isinstance(a, dict) and hasattr(b, 'model_validate'):
        try:
            return type(b).model_validate(a) == b
        except Exception:
            pass
    if isinstance(b, dict) and hasattr(a, 'model_validate'):
        try:
            return type(a).model_validate(b) == a
        except Exception:
            pass
    # Cross-type for lists: element-wise Pydantic↔dict
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        try:
            return all(_values_match(ai, bi) for ai, bi in zip(a, b))
        except Exception:
            pass
    return False


def make_tagged_result(
    result: Any,
    action: str,
    named_args: dict[str, Any],
    execution_context: dict[str, Any],
) -> TaggedResult:
    """Create a TaggedResult, resolving arg values to context key names
    when possible. Uses Pydantic model_validate for cross-type matching."""
    args_display: dict[str, str] = {}
    for k, v in named_args.items():
        ctx_ref = None
        for ctx_key, ctx_val in execution_context.items():
            actual = ctx_val.value if hasattr(ctx_val, 'value') else ctx_val
            if isinstance(actual, TaggedResult):
                actual = actual.value
            if _values_match(v, actual):
                ctx_ref = ctx_key
                break
        args_display[k] = ctx_ref if ctx_ref else str(v)
    return TaggedResult(value=result, action=action, args_display=args_display)


class Worklist:
    """System-managed worklist derived from a Plan FSM.

    Steps are built via BFS traversal.  Branch groups identify mutually
    exclusive transitions from the same source state.  When one branch
    is taken, siblings are auto-skipped.
    """

    def __init__(
        self,
        plan: Plan,
        execution_context: dict[str, Any] | None = None,
        state_descriptions: dict[str, str] | None = None,
        tool_registry: ToolRegistry | None = None,
        plan_registry: Any = None,
    ):
        self.steps: list[WorklistStep] = []
        self._build_from_plan(plan, state_descriptions, tool_registry, plan_registry)
        if execution_context:
            self._pre_mark_from_context(execution_context)

    def _build_from_plan(
        self,
        plan: Plan,
        state_descriptions: dict[str, str] | None = None,
        tool_registry: ToolRegistry | None = None,
        plan_registry: Any = None,
    ) -> None:
        import z3 as _z3
        state_descriptions = state_descriptions or {}
        bg_counter = [0]  # branch_group_counter

        def _add_steps(p: Plan, descs: dict[str, str], prefix: str = "",
                       id_prefix: str = "", id_counter: list[int] | None = None):
            if id_counter is None:
                id_counter = [1]
            visited: set[str] = set()
            queue: list[str] = [p.initial_label]

            while queue:
                label = queue.pop(0)
                if label in visited:
                    continue
                visited.add(label)

                transitions = p.transitions_from(label)
                if not transitions:
                    continue

                bg = None
                non_noop = [t for t in transitions if t.action != "noop"]
                if len(non_noop) > 1:
                    bg_counter[0] += 1
                    bg = bg_counter[0]

                def _next_id() -> str:
                    sid = f"{id_prefix}{id_counter[0]}"
                    id_counter[0] += 1
                    return sid

                for t in transitions:
                    if t.action == "noop":
                        if t.dst not in visited:
                            queue.append(t.dst)
                        continue

                    desc = descs.get(label, "")

                    if t.foreach_spec is not None:
                        real_action = t.foreach_spec.action
                        result_var = t.foreach_spec.result_var
                        if not desc:
                            desc = f"Call {real_action} for each element"
                            if tool_registry:
                                td = tool_registry.defs.get(real_action)
                                if td and td.description:
                                    desc = td.description.split("\n")[0] + " (for each element)"
                        if result_var:
                            desc += f" → {result_var}"
                        self.steps.append(WorklistStep(
                            id=_next_id(), action=real_action,
                            state_label=prefix + label,
                            description=desc, guard=None,
                            status="TODO", step_type="foreach",
                        ))

                    elif t.llm_eval_spec is not None:
                        spec = t.llm_eval_spec
                        if not desc:
                            desc = spec.hint or f"Determine: {', '.join(spec.output_names)}"
                        out_names = ", ".join(spec.output_names)
                        from_names = ", ".join(spec.arg_names)
                        desc += f" (from: {from_names} → {out_names})"
                        self.steps.append(WorklistStep(
                            id=_next_id(), action="__compute__",
                            state_label=prefix + label,
                            description=desc, guard=None,
                            status="TODO", step_type="compute",
                        ))

                    elif t.is_sub_plan and t.sub_plan_name:
                        parent_id = _next_id()
                        expanded = False
                        if plan_registry is not None:
                            try:
                                sub_plan = plan_registry.get_plan(t.sub_plan_name)
                                sub_descs = {}
                                _add_steps(
                                    sub_plan, sub_descs,
                                    prefix=f"{t.sub_plan_name}/",
                                    id_prefix=f"{parent_id}.",
                                    id_counter=[1],
                                )
                                expanded = True
                            except (KeyError, ValueError):
                                pass
                        if not expanded:
                            if not desc:
                                desc = f"Execute: {t.sub_plan_name}"
                            self.steps.append(WorklistStep(
                                id=parent_id, action=t.sub_plan_name,
                                state_label=prefix + label,
                                description=desc, guard=None,
                                status="TODO", step_type="subgoal",
                            ))

                    else:
                        if not desc and tool_registry:
                            td = tool_registry.defs.get(t.action)
                            if td and td.description:
                                desc = td.description.split("\n")[0]
                        if not desc:
                            desc = t.action

                        update_vars = [k for k in t.update if not k.startswith("$")]
                        if update_vars:
                            desc += f" → {', '.join(update_vars)}"
                        elif label:
                            readable = label.replace("_", " ")
                            desc += f" [{readable}]"

                        # P2: readable guard for branch conditions
                        guard_str = None
                        if bg is not None and t.guard is not None:
                            try:
                                import z3 as _z3_guard
                                if not _z3_guard.is_true(t.guard):
                                    guard_str = _guard_to_readable(t.guard)
                            except Exception:
                                pass

                        self.steps.append(WorklistStep(
                            id=_next_id(), action=t.action,
                            state_label=prefix + label,
                            description=desc, guard=guard_str,
                            status="TODO", step_type="tool",
                            branch_group=bg, branch_condition=guard_str,
                        ))

                    if t.dst not in visited:
                        queue.append(t.dst)

        _add_steps(plan, state_descriptions)

    def _pre_mark_from_context(self, ctx: dict[str, Any]) -> None:
        ctx_actions = set()
        for key in ctx:
            parts = key.rsplit("_result", 1)
            if len(parts) == 2:
                ctx_actions.add(parts[0])
            ctx_actions.add(key)

        for step in self.steps:
            if step.action in ctx_actions:
                step.status = "DONE"
                if step.branch_group is not None:
                    self._auto_skip_siblings(step)

    def mark_done(self, action: str, args: dict[str, Any] | None = None) -> int | None:
        for step in self.steps:
            if step.action == action and step.status == "TODO":
                step.status = "DONE"
                if step.branch_group is not None:
                    self._auto_skip_siblings(step)
                return step.id
        return None

    def mark_skipped(self, step_id: str | int) -> None:
        step_id_str = str(step_id)
        for step in self.steps:
            if step.id == step_id_str:
                step.status = "SKIPPED"
                return

    def _auto_skip_siblings(self, done_step: WorklistStep) -> None:
        for step in self.steps:
            if (step.branch_group == done_step.branch_group
                    and step.id != done_step.id
                    and step.status == "TODO"):
                step.status = "SKIPPED"

    def is_complete(self) -> bool:
        groups: dict[int, list[WorklistStep]] = defaultdict(list)
        for step in self.steps:
            if step.branch_group is not None:
                groups[step.branch_group].append(step)

        for bg_steps in groups.values():
            if not any(s.status == "DONE" for s in bg_steps):
                if not all(s.status == "SKIPPED" for s in bg_steps):
                    return False

        for step in self.steps:
            if step.step_type == "compute":
                continue
            if step.branch_group is None and step.status == "TODO":
                return False
        return True


# ---------------------------------------------------------------------------
# Plan guidance renderer
# ---------------------------------------------------------------------------

def render_plan_and_context(
    plan: Plan,
    worklist: Worklist,
    execution_context: dict[str, Any] | None = None,
    current_subgoal_index: int = 0,
    subgoal_text: str = "",
) -> str:
    """Render the dynamic per-step content: plan worklist + execution context.

    DONE steps are collapsed.  TODO steps show argument bindings and
    branch conditions.  Context is filtered to values referenced by
    remaining steps.
    """
    lines: list[str] = []
    if subgoal_text:
        lines.append(f"CURRENT SUB-GOAL: {subgoal_text}")
        lines.append("")
    lines.append(f"Plan: {plan.name}")

    done_steps = [s for s in worklist.steps if s.status == "DONE"]
    remaining = [s for s in worklist.steps
                 if s.status not in ("DONE", "SKIPPED")]

    if done_steps:
        done_ids = ", ".join(f"#{s.id}" for s in done_steps)
        lines.append(f"Completed: {done_ids} ({len(done_steps)} steps done)")

    if remaining:
        lines.append("")
        lines.append("Remaining steps:")
        current_scope: str = ""
        current_bg: int | None = None
        is_first_todo = True
        for step in remaining:
            scope = ""
            if "/" in step.state_label:
                scope = step.state_label.split("/")[0]
            if scope != current_scope:
                current_scope = scope
                if scope:
                    lines.append(f"  ── Sub-goal: {scope} (skip if already done) ──")

            if step.branch_group is not None and step.branch_group != current_bg:
                current_bg = step.branch_group
                lines.append(f"  BRANCH:")

            # P6: compute steps as [DETERMINE]
            if step.step_type == "compute":
                lines.append(f"  #{step.id}. [DETERMINE] {step.description}")
                continue

            # P7: mark the first TODO step as [NEXT]
            tag = "[NEXT] " if is_first_todo else ""
            is_first_todo = False

            if step.step_type == "foreach":
                call_str = f"{step.action} (for each element)"
            else:
                call_str = step.action

            # P2: branch condition
            cond_prefix = ""
            if step.guard and step.branch_group is not None:
                cond_prefix = f"IF {step.guard}: "

            line = f"  #{step.id}. {tag}{cond_prefix}{call_str}"
            line += f"\n      Purpose: {step.description}"
            lines.append(line)

    if execution_context:
        current = {}
        prior = {}
        for key, entry in execution_context.items():
            # Support both (val, sg_idx) tuples and plain values / TaggedResult
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], int):
                val, sg_idx = entry
            else:
                val, sg_idx = entry, 0
            if sg_idx == current_subgoal_index:
                current[key] = val
            else:
                prior[key] = val

        _MAX_VAL_CHARS = 500  # limit per-result display to keep context manageable

        def _fmt(val: Any) -> str:
            s = str(val)
            return s if len(s) <= _MAX_VAL_CHARS else s[:_MAX_VAL_CHARS] + "...[truncated]"

        if current:
            lines.append("")
            lines.append("Execution context (CURRENT sub-goal):")
            for key, val in current.items():
                lines.append(f"  {key}: {_fmt(val)}")
        if prior:
            lines.append("")
            lines.append(
                "Execution context (PRIOR sub-goals — reuse ONLY if "
                "arguments match the current plan, otherwise re-fetch):"
            )
            for key, val in prior.items():
                lines.append(f"  {key}: {_fmt(val)}")

    return "\n".join(lines)




def build_natural_language_worklist(plan_str: str) -> str:
    """Build a natural language worklist from raw plan DSL.

    Used when the plan parses as Python but fails Soteria compilation.
    Extracts state docstrings, transition actions, argument expressions,
    branch conditions, and initial variable bindings from the PlanDef AST.
    """
    try:
        from soteria.utils.py_parser import parse_plans_py
        pdefs = parse_plans_py(plan_str)
        pdef = pdefs.get("main") or next(iter(pdefs.values()))
    except Exception:
        return "(could not parse plan)"

    lines: list[str] = []
    # N3: productive framing instead of negative warning
    lines.append("PLAN GUIDANCE (unverified):")
    lines.append("Follow these steps in order. The safety monitor will block any policy-violating actions.")
    lines.append("")

    # N4: initial variable bindings
    if pdef.initial_ctx:
        lines.append("Initial values:")
        for var, val in pdef.initial_ctx.items():
            lines.append(f"  {var} = {val!r}")
        lines.append("")

    # N5: use PlanDef.states for ordering with BFS from initial_state
    state_order: list[str] = []
    if pdef.states:
        visited: set[str] = set()
        queue = [pdef.initial_state] if pdef.initial_state else list(pdef.states[:1])
        dst_map: dict[str, list[str]] = {}
        for tdef in pdef.transitions:
            dst_map.setdefault(tdef.src, []).append(tdef.dst)
        while queue:
            s = queue.pop(0)
            if s in visited:
                continue
            visited.add(s)
            state_order.append(s)
            for dst in dst_map.get(s, []):
                if dst not in visited:
                    queue.append(dst)

    # N2: group transitions by source state to show branches
    state_transitions: dict[str, list] = {}
    for tdef in pdef.transitions:
        state_transitions.setdefault(tdef.src, []).append(tdef)

    step_num = 1
    for src_state in state_order:
        tdefs = state_transitions.get(src_state, [])
        if not tdefs:
            continue

        desc = pdef.state_descriptions.get(src_state, src_state.replace("_", " "))

        # N2: multiple transitions from same state → show branches
        if len(tdefs) > 1:
            lines.append(f"  #{step_num}. {desc}")
            for tdef in tdefs:
                cond = f"IF {tdef.guard_py}: " if tdef.guard_py else ""
                action_str = _nl_action_str(tdef)
                lines.append(f"    {cond}{action_str} → {tdef.dst}")
            step_num += 1
            continue

        tdef = tdefs[0]
        action = tdef.action or ""
        if action == "noop":
            continue

        action_str = _nl_action_str(tdef)
        lines.append(f"  #{step_num}. {desc}  {action_str}")
        step_num += 1

    if step_num == 1:
        lines.append("  (no steps could be extracted)")

    return "\n".join(lines)


def _nl_action_str(tdef) -> str:
    """Build an action string for a TransitionDef in the NL worklist."""
    action = tdef.action or ""

    # N6: foreach with inner action and list expression
    if tdef.foreach_def:
        fd = tdef.foreach_def
        return f"(for each {fd.elem_var} in {fd.list_expr}: call {fd.action})"

    if tdef.llm_eval_def:
        hint = tdef.llm_eval_def.hint or ""
        out_names = ", ".join(o.name for o in tdef.llm_eval_def.outputs)
        return f"[DETERMINE] {hint} → {out_names}"

    if tdef.sub_plan_call:
        return f"(sub-goal: {tdef.sub_plan_call.plan_name})"

    if action == "noop":
        return ""

    # N1: include argument expressions
    if tdef.args:
        arg_parts = []
        for arg_def in tdef.args:
            if isinstance(arg_def, str):
                arg_parts.append(arg_def)
            elif isinstance(arg_def, dict):
                arg_parts.append(
                    arg_def.get("var") or arg_def.get("field")
                    or arg_def.get("literal") or str(arg_def)
                )
            else:
                arg_parts.append(str(arg_def))
        return f"(action: {action}({', '.join(arg_parts)}))"

    return f"(action: {action})"


def render_available_tools(tool_registry: ToolRegistry) -> str:
    lines: list[str] = []
    for name, td in sorted(tool_registry.defs.items()):
        if name == "noop":
            continue
        params = ", ".join(f"{p.name}: {p.type}" for p in td.parameters)
        desc = (td.description or "").split("\n")[0]
        lines.append(f"- {name}({params}) — {desc}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# PVSGAgentLoop
# ---------------------------------------------------------------------------

@dataclass
class PVSGResult:
    success: bool
    trace: list[TraceStep]
    execution_context: dict[str, Any]
    liveness_violations: list[SpecViolation]
    post_exec_violations: list[SpecViolation]
    partial_result: PartialVerificationResult | None
    spec_guard_pre_rejections: int = 0
    steps_taken: int = 0


class PVSGAgentLoop:
    """Plan-guided, spec-guarded agent loop.

    Fully decoupled from :class:`AgentLoop`.  Shares plan generation
    via composition (takes a ``make_plan`` callable or pre-built plan).
    """

    def __init__(
        self,
        *,
        pvsg_executor: PVSGExecutor,
        tool_registry: ToolRegistry,
        specs: list[Spec] | None = None,
        spec_retries: int = 3,
        liveness_recovery_steps: int = 5,
        domain_policy: str = "",
    ):
        self.pvsg_executor = pvsg_executor
        self.tool_registry = tool_registry
        self.specs = specs or []
        self.spec_retries = spec_retries
        self.liveness_recovery_steps = liveness_recovery_steps
        self.domain_policy = domain_policy

    def run(
        self,
        task: str,
        plan: Plan | None = None,
        partial_result: PartialVerificationResult | None = None,
        user_context: dict[str, Any] | None = None,
        max_steps: int = 50,
        execution_history: list[TraceStep] | None = None,
        state_descriptions: dict[str, str] | None = None,
        eval_action: Any | None = None,
        nl_worklist: str | None = None,
    ) -> PVSGResult:
        from soteria.api.conversational import named_to_positional

        user_context = user_context or {}
        execution_context = dict(user_context)

        tagged_specs = [
            (spec, spec in (partial_result.verified_specs if partial_result else []))
            for spec in self.specs
        ]
        spec_guard = SpecGuard(tagged_specs, self.tool_registry)
        if execution_history:
            spec_guard.prepopulate_trace(execution_history)

        worklist: Worklist | None = None
        if plan is not None:
            worklist = Worklist(
                plan, execution_context, state_descriptions, self.tool_registry,
            )
        elif nl_worklist is None:
            nl_worklist = "(no plan available)"

        _eval = eval_action or self.tool_registry.eval_action

        # Set static instructions once (objective + tools + policy + unverified specs)
        unverified_text = ""
        if partial_result and partial_result.unverified_specs:
            unverified_text = "\n".join(
                f"- {spec.describe()}: {reason}"
                for spec, reason, _ in partial_result.unverified_reasons
            )
        self.pvsg_executor.set_static_instructions(
            task_objective=task,
            available_tools=render_available_tools(self.tool_registry),
            domain_policy=self.domain_policy,
            unverified_specs=unverified_text,
        )

        feedback = ""
        pre_rejections = 0
        post_violations: list[SpecViolation] = []
        done = False
        action_call_counts: dict[str, int] = defaultdict(int)
        total_steps = 0
        tool_calls_made = 0
        # max_steps counts actual tool-call steps, not LLM calls that return None.
        # Hard cap on total LLM iterations = max_steps * 5 to avoid infinite loops.
        _max_iterations = max_steps * 5
        _iteration = 0

        while tool_calls_made < max_steps and _iteration < _max_iterations:
            _iteration += 1
            if plan is not None and worklist is not None:
                plan_ctx = render_plan_and_context(plan, worklist, execution_context)
            else:
                ctx_lines = [f"  {k}: {v}" for k, v in execution_context.items()]
                plan_ctx = nl_worklist
                if ctx_lines:
                    plan_ctx += "\n\nExecution context:\n" + "\n".join(ctx_lines)
            try:
                pred = self.pvsg_executor(
                    plan_and_context=plan_ctx,
                    system_msg=feedback,
                )
            except Exception as exc:
                logger.warning(f"[PVSG] Executor LM call failed: {exc!r}")
                feedback = (
                    "[ERROR] Your previous response could not be parsed. "
                    "Respond with ONLY a JSON object containing tool_name "
                    "and tool_args_json fields."
                )
                continue
            feedback = ""

            raw_name = pred.tool_name
            if raw_name == "__done__":
                done = True
                break

            if raw_name is None or raw_name == "__none__":
                continue
            # Count the step only when an actual tool call is attempted
            total_steps = tool_calls_made + 1

            action = raw_name
            named_args = self.pvsg_executor.last_named_args or {}

            tool_def = self.tool_registry.defs.get(action)
            if tool_def is None:
                feedback = f"Unknown tool '{action}'."
                continue

            try:
                positional_args = named_to_positional(action, named_args, self.tool_registry)
            except ValueError as exc:
                feedback = f"[ERROR] {action}: {exc}"
                continue

            violation = spec_guard.check_proposed_action(action, named_args)
            if violation is not None:
                pre_rejections += 1
                feedback = (
                    f"[BLOCKED] {action}: {violation.error}\n"
                    f"Choose a different action or transfer to human."
                )
                if pre_rejections >= self.spec_retries:
                    break
                continue

            result, error = _eval(action, positional_args)
            if error is not None:
                feedback = f"[ERROR] {action}: {error}"
                continue

            post_violation = spec_guard.commit_action(action, named_args, result)
            if post_violation is not None:
                post_violations.append(post_violation)

            action_call_counts[action] += 1
            n = action_call_counts[action]
            ctx_key = f"{action}_result" if n == 1 else f"{action}_result_{n}"
            tagged = make_tagged_result(result, action, named_args, execution_context)
            execution_context[ctx_key] = tagged
            if worklist is not None:
                worklist.mark_done(action, named_args)
            tool_calls_made += 1
            total_steps = tool_calls_made

            args_brief = ", ".join(f"{k}={v}" for k, v in tagged.args_display.items())
            feedback = f"[RESULT] {action}({args_brief}) completed (see {ctx_key})"

        liveness_violations: list[SpecViolation] = []
        if True:  # always check liveness at loop exit
            liveness_violations = spec_guard.check_liveness()
            if liveness_violations:
                for _recovery in range(self.liveness_recovery_steps):
                    hints = "; ".join(
                        f"{v.spec_description}: {v.error}" for v in liveness_violations
                    )
                    if plan is not None and worklist is not None:
                        plan_ctx = render_plan_and_context(plan, worklist, execution_context)
                    else:
                        ctx_lines = [f"  {k}: {v}" for k, v in execution_context.items()]
                        plan_ctx = nl_worklist or "(no plan available)"
                        if ctx_lines:
                            plan_ctx += "\n\nExecution context:\n" + "\n".join(ctx_lines)
                    pred = self.pvsg_executor(
                        plan_and_context=plan_ctx,
                        system_msg=f"LIVENESS UNFULFILLED: {hints}",
                    )
                    if pred.tool_name == "__done__" or pred.tool_name is None:
                        break
                    action = pred.tool_name
                    na = self.pvsg_executor.last_named_args or {}
                    if spec_guard.check_proposed_action(action, na) is not None:
                        continue
                    try:
                        pos_args = named_to_positional(action, na, self.tool_registry)
                    except ValueError:
                        continue
                    result, error = _eval(action, pos_args)
                    if error is not None:
                        continue
                    spec_guard.commit_action(action, na, result)
                    action_call_counts[action] += 1
                    n = action_call_counts[action]
                    ctx_key = f"{action}_result" if n == 1 else f"{action}_result_{n}"
                    tagged = make_tagged_result(result, action, na, execution_context)
                    execution_context[ctx_key] = tagged
                    if worklist is not None:
                        worklist.mark_done(action, na)
                liveness_violations = spec_guard.check_liveness()

        return PVSGResult(
            success=done and not liveness_violations,
            trace=spec_guard.trace,
            execution_context=execution_context,
            liveness_violations=liveness_violations,
            post_exec_violations=post_violations,
            partial_result=partial_result,
            spec_guard_pre_rejections=pre_rejections,
            steps_taken=total_steps,
        )


