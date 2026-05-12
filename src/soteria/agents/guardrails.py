"""Pluggable guardrail extensions for the Orchestrator.

Guardrails constrain what the Executor can do without making the
tool-vs-text decision themselves.  They:

- Limit available tools via ``before_step``
- Block invalid actions with feedback via ``after_step``
- Track execution progress via ``on_tool_result``

Three implementations:

- :class:`PGASGuardrail` — strict FSM enforcement via :class:`soteria.system.PGAS`
- :class:`PVSGGuardrail` — plan-as-guidance with runtime spec guard
- :class:`LLMJudgeGuardrail` — per-action LLM review
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from soteria.agents.executor import ExecutorStep
from soteria.agents.messages import SystemMessage
from soteria.plan.plan import Plan
from soteria.plan.transition import Val, Var
from soteria.utils.compile import ToolRegistry, PlanRegistry


# ---------------------------------------------------------------------------
# Abstract guardrail
# ---------------------------------------------------------------------------

DONE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "__done__",
        "description": "Signal that the task is complete. The summary is your final response to the user.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "A concise, user-facing summary of what was accomplished.",
                },
            },
            "required": ["summary"],
        },
    },
}

YIELD_TO_USER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "__yield_to_user__",
        "description": "Send a message to the user and wait for their response. Use this to ask questions, request confirmation, or provide intermediate updates.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "The message to send to the user.",
                },
            },
            "required": ["message"],
        },
    },
}


class Guardrail(ABC):
    """Abstract guardrail intercepting execution steps."""

    @property
    def max_retries(self) -> int:
        """Max consecutive rejections before the Orchestrator gives up."""
        return 3

    @property
    def liveness_recovery_steps(self) -> int:
        """Extra steps the executor gets to satisfy liveness specs after ``__done__``."""
        return 5

    @abstractmethod
    def init_state(self, plan: Plan | None, **kwargs: Any) -> Any:
        """Initialize guardrail-specific state (PGAS instance, worklist, etc.)."""
        ...

    @abstractmethod
    def before_step(self, guardrail_state: Any) -> tuple[list[dict], str]:
        """Pre-step: return ``(available_tools_schema, plan_context_str)``.

        Constrains which tools the Executor sees and provides plan context.
        """
        ...

    @abstractmethod
    def after_step(
        self, step: ExecutorStep, guardrail_state: Any,
    ) -> tuple[ExecutorStep | None, str]:
        """Post-step: validate proposed action.

        Returns ``(validated_step, feedback)``.  *None* step means blocked;
        the feedback string is fed back to the Executor for retry.
        """
        ...

    @abstractmethod
    def on_tool_result(
        self, action: str, args: dict[str, Any], result: Any,
        guardrail_state: Any,
    ) -> None:
        """Post-execution: advance plan state, update worklist, etc."""
        ...

    @abstractmethod
    def is_complete(self, guardrail_state: Any) -> bool:
        """Whether execution has reached an accepting/terminal state."""
        ...

    def check_before_done(self, guardrail_state: Any) -> str | None:
        """Called when the executor signals ``__done__``.

        Returns a feedback string if the executor should NOT stop yet
        (e.g., unsatisfied liveness specs).  Returns *None* to allow
        the stop.  The Orchestrator will feed the feedback back and
        give the executor ``liveness_recovery_steps`` additional steps.
        """
        return None

    def get_executor_prompt(self, task_objective: str = "", **kwargs: Any) -> str:
        """Return the system prompt for the executor in this guardrail's mode."""
        return ""


# ---------------------------------------------------------------------------
# PGAS guardrail state
# ---------------------------------------------------------------------------

@dataclass
class PGASGuardrailState:
    """State managed by :class:`PGASGuardrail`.

    Wraps a real :class:`~soteria.system.PGAS` instance and its
    :class:`~soteria.system.SystemConfig` rather than reimplementing
    FSM semantics.
    """
    plan: Plan
    pgas: Any = None
    config: Any = None
    accepted: bool = False
    halted: bool = False
    error: str | None = None

    @property
    def current_label(self) -> str:
        return self.config.plan_id.label if self.config else self.plan.initial_label

    @property
    def sigma(self) -> dict[str, Any]:
        return self.config.plan_id.context if self.config else {}


# ---------------------------------------------------------------------------
# PGAS guardrail
# ---------------------------------------------------------------------------

class PGASGuardrail(Guardrail):
    """Strict FSM enforcement delegating to a real :class:`PGAS` instance.

    All guard evaluation, state updates (``eval_z3``), and auto-fire
    rules (llm_eval, foreach, noop) are handled by PGAS itself.  This
    guardrail bridges PGAS ↔ Orchestrator rather than reimplementing
    FSM semantics.
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry | None = None,
        llm_eval_tool_fn: Any = None,
        task_context: str | None = None,
    ):
        self._tool_registry = tool_registry
        self._plan_registry = plan_registry
        self._llm_eval_tool_fn = llm_eval_tool_fn
        self._task_context = task_context

    def get_executor_prompt(self, task_objective: str = "") -> str:
        from soteria.agents.executor import PGAS_EXECUTOR_PROMPT
        return PGAS_EXECUTOR_PROMPT

    def init_state(self, plan: Plan | None, **kwargs: Any) -> PGASGuardrailState:
        from soteria.system import PGAS, SystemConfig, PlanID

        if plan is None:
            raise ValueError("PGASGuardrail requires a compiled plan")

        def _noop_agent(msg: Any) -> None:
            pass

        pgas = PGAS(
            plan=plan,
            policy=lambda l, a, args: plan.policy(l, a, args) if hasattr(plan, "policy") else None,
            parse_call=lambda x: None,
            eval_action=self._tool_registry.eval_action,
            err_tool_call=lambda a, args, e: None,
            err_guard=lambda a, v: None,
            continue_prompt=lambda l, c: None,
            tool_registry=self._tool_registry,
            plan_registry=self._plan_registry,
            llm_eval_tool_fn=self._llm_eval_tool_fn,
            task_context=self._task_context,
        )

        config = SystemConfig(
            agent=_noop_agent,
            plan_id=PlanID(
                label=plan.initial_label,
                context=dict(plan.concrete_initial_ctx),
                pending=None,
            ),
            input_queue=[],
            output_history=[],
            trace=[],
        )

        return PGASGuardrailState(plan=plan, pgas=pgas, config=config)

    def before_step(self, gs: PGASGuardrailState) -> tuple[list[dict], str]:
        self._auto_fire(gs)

        label = gs.current_label
        sigma = gs.sigma

        enabled_names = gs.pgas.enabled_actions(label, sigma)
        enabled_names = [a for a in enabled_names if a != "noop"]

        tools = self._tool_registry.get_openai_schemas(enabled_names)
        context = self._build_plan_context(gs.plan, label, sigma, enabled_names)
        return tools, context

    def _auto_fire(self, gs: PGASGuardrailState, max_auto: int = 20) -> None:
        """Fire llm_eval, foreach, and noop transitions automatically.

        Mirrors PGAS Phase 0: these transitions don't require executor
        input.  Loops until reaching a state that needs the executor
        or hitting an accepting/halting state.
        """
        from soteria.system import Halt, _eval_guard, _apply_update, _transition_provenance, TraceEvent, Rule, PlanID

        for _ in range(max_auto):
            if gs.accepted or gs.halted:
                return

            plan = gs.plan
            label = gs.current_label
            sigma = gs.sigma
            typing_ctx = plan.typing_ctx.get(label, {})

            # Auto-fire llm_eval
            for t in plan.transitions_from(label):
                if t.llm_eval_spec is not None and _eval_guard(t.guard, sigma, typing_ctx):
                    result = gs.pgas._execute_llm_eval(t, sigma, gs.config)
                    if isinstance(result, Halt):
                        gs.halted = True
                        gs.error = f"llm_eval halt at {label}"
                        return
                    gs.config = result
                    if result.plan_id.label in plan.accepting:
                        gs.accepted = True
                    elif result.plan_id.label in plan.halting:
                        gs.halted = True
                    break
            else:
                # Auto-fire foreach
                for t in plan.transitions_from(label):
                    if t.foreach_spec is not None and _eval_guard(t.guard, sigma, typing_ctx):
                        result = gs.pgas._execute_foreach(t, sigma, gs.config)
                        if isinstance(result, Halt):
                            gs.halted = True
                            gs.error = f"foreach halt at {label}"
                            return
                        gs.config = result
                        if result.plan_id.label in plan.accepting:
                            gs.accepted = True
                        elif result.plan_id.label in plan.halting:
                            gs.halted = True
                        break
                else:
                    # Auto-fire noop-only states
                    guard_enabled = [
                        t for t in plan.transitions_from(label)
                        if _eval_guard(t.guard, sigma, typing_ctx)
                    ]
                    non_noop = [t for t in guard_enabled if t.action != "noop"]
                    noop_enabled = [t for t in guard_enabled if t.action == "noop"]
                    if not non_noop and noop_enabled:
                        t = noop_enabled[0]
                        new_sigma = _apply_update(
                            sigma, t.update, None, 0, typing_ctx,
                            self._tool_registry.nominal_pyty_ctx,
                        )
                        prov, prov_input_vars = _transition_provenance(t, set(sigma.keys()))
                        gs.config.trace.append(TraceEvent(
                            rule=Rule.CALL, src_label=label, action="noop",
                            args=(), result=0, dst_label=t.dst,
                            provenance=prov, input_vars=prov_input_vars,
                        ))
                        gs.config = gs.config.__class__(
                            agent=gs.config.agent,
                            plan_id=PlanID(label=t.dst, context=new_sigma, pending=None),
                            input_queue=gs.config.input_queue,
                            output_history=gs.config.output_history,
                            trace=gs.config.trace,
                        )
                        logger.debug(f"[PGASGuardrail] Auto-fire noop: {label} → {t.dst}")
                        if t.dst in plan.accepting:
                            gs.accepted = True
                        elif t.dst in plan.halting:
                            gs.halted = True
                        continue
                    # No auto-fire possible — need executor input
                    return

    def after_step(
        self, step: ExecutorStep, gs: PGASGuardrailState,
    ) -> tuple[ExecutorStep | None, str]:
        if step.tool_name is None:
            return step, ""

        pgas = gs.pgas
        label = gs.current_label
        sigma = gs.sigma

        positional_args = tuple((step.tool_args or {}).values())
        result = pgas.enabled(label, sigma, step.tool_name, positional_args, strict_match=False)
        if isinstance(result, str):
            enabled = pgas.enabled_actions(label, sigma)
            feedback = (
                f"Action '{step.tool_name}' rejected: {result}. "
                f"Available: {', '.join(enabled)}"
            )
            return None, feedback

        return step, ""

    def on_tool_result(
        self, action: str, args: dict[str, Any], result: Any,
        gs: PGASGuardrailState,
    ) -> None:
        from soteria.system import PlanID, TraceEvent, Rule
        from soteria.utils.z3_eval import eval_z3

        plan = gs.plan
        label = gs.current_label
        sigma = gs.sigma

        tool_def = self._tool_registry.defs.get(action)
        if tool_def and tool_def.parameters:
            positional_args = tuple(args.get(p.name) for p in tool_def.parameters)
        else:
            positional_args = tuple(args.values())

        enabled = gs.pgas.enabled(label, sigma, action, positional_args, strict_match=False)
        if isinstance(enabled, str):
            gs.error = f"on_tool_result: {enabled}"
            return

        transition, resolved_args = enabled[0]

        new_sigma = dict(sigma)
        new_sigma["$__result__"] = result
        if transition.update:
            typing_ctx = plan.typing_ctx.get(label, {})
            for var_name, expr in transition.update.items():
                try:
                    new_sigma[var_name] = eval_z3(expr, new_sigma, typing_ctx)
                except Exception as exc:
                    logger.warning(f"[PGASGuardrail] eval_z3 failed for {var_name}: {exc}")
                    if var_name == "$__result__":
                        new_sigma[var_name] = result

        gs.config = gs.config.__class__(
            agent=gs.config.agent,
            plan_id=PlanID(
                label=transition.dst,
                context=new_sigma,
                pending=None,
            ),
            input_queue=gs.config.input_queue,
            output_history=gs.config.output_history,
            trace=gs.config.trace,
        )

        gs.config.trace.append(TraceEvent(
            rule=Rule.CALL, src_label=label, dst_label=transition.dst,
            action=action, args=resolved_args, result=result,
        ))

        if transition.dst in plan.accepting:
            gs.accepted = True
        elif transition.dst in plan.halting:
            gs.halted = True

    def is_complete(self, gs: PGASGuardrailState) -> bool:
        return gs.accepted or gs.halted

    # -- Helpers -------------------------------------------------------------

    def _build_plan_context(
        self, plan: Plan, label: str, sigma: dict[str, Any],
        enabled_names: list[str],
    ) -> str:
        outgoing = plan.transitions_from(label)
        lines = [f"Current state: {label}"]

        if sigma:
            var_lines = [
                f"  {k} = {v!r}"
                for k, v in sigma.items()
                if not k.startswith("$__result__")
            ]
            if var_lines:
                lines.append("Variables:\n" + "\n".join(var_lines))

        lines.append("Available actions:")
        enabled_set = set(enabled_names)
        for t in outgoing:
            if t.action not in enabled_set:
                continue

            args_str = ", ".join(
                f"{a.name}" if isinstance(a, Var) else repr(a)
                for a in t.raw_args
            )
            line = f"  {t.action}({args_str}) -> {t.dst}"

            resolved_parts = []
            for a in t.raw_args:
                if isinstance(a, Var) and a.name in sigma:
                    val = sigma[a.name]
                    val_str = repr(val)
                    if len(val_str) > 80:
                        val_str = val_str[:77] + "..."
                    resolved_parts.append(f"{a.name}={val_str}")
            if resolved_parts:
                line += f"  [{', '.join(resolved_parts)}]"

            if t.guard is not None:
                guard_str = str(t.guard)
                if len(guard_str) > 100:
                    guard_str = guard_str[:97] + "..."
                line += f"\n    guard: {guard_str}"

            lines.append(line)

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# PVSG guardrail state
# ---------------------------------------------------------------------------

@dataclass
class PVSGGuardrailState:
    """State managed by :class:`PVSGGuardrail`."""
    plan: Plan | None
    worklist: Any = None
    spec_guard: Any = None
    nl_worklist: str | None = None
    execution_context: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    liveness_violations: list = field(default_factory=list)
    pre_rejections: int = 0


# ---------------------------------------------------------------------------
# PVSG guardrail
# ---------------------------------------------------------------------------

class PVSGGuardrail(Guardrail):
    """Plan-as-guidance with runtime spec guard.

    ``before_step``: renders worklist (TODO/DONE steps) and provides
    ALL domain tools (not constrained by FSM).

    ``after_step``: runs ``SpecGuard.check_proposed_action()`` to block
    safety-violating actions.

    ``on_tool_result``: commits action to spec guard, marks worklist step done.
    """

    PVSG_INSTRUCTIONS_TEMPLATE = """\
You are executing a task guided by a plan.

OBJECTIVE: {task_objective}

RULES:
- You may call any available tool, not just those in the plan.
- Use argument values from the execution context as indicated by the plan's argument bindings.
- Follow the plan's ordering when possible.
- A spec guard enforces POLICY RULES automatically. If it blocks an action:
  * "no call to X found" → you must call X first (ordering requirement)
  * "constraint failed" → a required condition is not met (check the policy)
  Do NOT retry the blocked action. Read the violation, take the prerequisite
  step, or transfer to a human agent.
- When the task is complete, call the '__done__' tool.

For tool arguments, pass ACTUAL VALUES from the execution context — NOT variable
names from the plan.
{policy_section}{specs_section}"""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        specs: list | None = None,
        domain_policy: str = "",
        spec_retries: int = 3,
    ):
        self._tool_registry = tool_registry
        self._specs = specs or []
        self._domain_policy = domain_policy
        self._spec_retries = spec_retries

    def get_executor_prompt(self, task_objective: str = "", unverified_specs: str = "") -> str:
        policy_section = f"\n\n═══ POLICY ═══\n{self._domain_policy}" if self._domain_policy else ""
        specs_section = (
            "\n\n═══ UNVERIFIED SAFETY REQUIREMENTS ═══\n"
            "The following policy rules could NOT be statically verified.\n"
            "You must be extra careful to satisfy them at runtime:\n"
            + unverified_specs
        ) if unverified_specs else ""
        return self.PVSG_INSTRUCTIONS_TEMPLATE.format(
            task_objective=task_objective,
            policy_section=policy_section,
            specs_section=specs_section,
        )

    def init_state(self, plan: Plan | None, **kwargs: Any) -> PVSGGuardrailState:
        from soteria.api.pvsg import Worklist
        from soteria.verify.spec_guard import SpecGuard

        worklist = Worklist(plan, tool_registry=self._tool_registry) if plan else None

        tagged_specs = kwargs.get("tagged_specs", [(s, False) for s in self._specs])
        spec_guard = SpecGuard(tagged_specs, self._tool_registry) if self._specs else None

        return PVSGGuardrailState(
            plan=plan,
            worklist=worklist,
            spec_guard=spec_guard,
            nl_worklist=kwargs.get("nl_worklist"),
            execution_context=dict(kwargs.get("execution_context", {})),
        )

    def before_step(self, gs: PVSGGuardrailState) -> tuple[list[dict], str]:
        tools = self._tool_registry.get_openai_schemas() + [DONE_TOOL_SCHEMA]

        if gs.plan and gs.worklist:
            from soteria.api.pvsg import render_plan_and_context
            context = render_plan_and_context(gs.plan, gs.worklist)
        elif gs.nl_worklist:
            context = gs.nl_worklist
        else:
            context = ""

        return tools, context

    def after_step(
        self, step: ExecutorStep, gs: PVSGGuardrailState,
    ) -> tuple[ExecutorStep | None, str]:
        if step.tool_name is None:
            return step, ""

        if step.tool_name == "__done__":
            gs.done = True
            return step, ""

        if gs.spec_guard is not None:
            violation = gs.spec_guard.check_proposed_action(step.tool_name, step.tool_args or {})
            if violation is not None:
                gs.pre_rejections += 1
                feedback = (
                    f"[BLOCKED] Action '{step.tool_name}' violates: {violation.spec_description}\n"
                    f"Reason: {violation.error}"
                )
                if violation.fix_hint:
                    feedback += f"\nHint: {violation.fix_hint}"
                return None, feedback

        return step, ""

    def on_tool_result(
        self, action: str, args: dict[str, Any], result: Any,
        gs: PVSGGuardrailState,
    ) -> None:
        if gs.spec_guard is not None:
            gs.spec_guard.commit_action(action, args or {}, result)

        if gs.worklist is not None:
            gs.worklist.mark_done(action, args)

        gs.execution_context[f"${action}_result"] = result

    def is_complete(self, gs: PVSGGuardrailState) -> bool:
        if gs.done:
            return True
        if gs.worklist is not None:
            return gs.worklist.is_complete()
        return False

    def check_before_done(self, gs: PVSGGuardrailState) -> str | None:
        if gs.spec_guard is None:
            return None
        violations = gs.spec_guard.check_liveness()
        if not violations:
            return None
        gs.liveness_violations = violations
        hints = "; ".join(f"{v.spec_description}: {v.error}" for v in violations)
        return f"LIVENESS UNFULFILLED — you must satisfy these before stopping: {hints}"


# ---------------------------------------------------------------------------
# LLM Judge guardrail state
# ---------------------------------------------------------------------------

@dataclass
class LLMJudgeGuardrailState:
    """State managed by :class:`LLMJudgeGuardrail`."""
    rejections: int = 0
    max_rejections: int = 3


# ---------------------------------------------------------------------------
# LLM Judge guardrail
# ---------------------------------------------------------------------------

class LLMJudgeGuardrail(Guardrail):
    """Per-action LLM review guardrail.

    ``after_step``: calls a judge LLM to review whether the proposed
    action violates policy.  Blocks if the judge says VIOLATION.
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        judge_config: Any = None,
        domain_policy: str = "",
    ):
        self._tool_registry = tool_registry
        self._judge_config = judge_config
        self._domain_policy = domain_policy

    def get_executor_prompt(self, task_objective: str = "", **kwargs: Any) -> str:
        from soteria.agents.executor import PGAS_EXECUTOR_PROMPT
        return PGAS_EXECUTOR_PROMPT

    def init_state(self, plan: Plan | None, **kwargs: Any) -> LLMJudgeGuardrailState:
        return LLMJudgeGuardrailState()

    def before_step(self, gs: LLMJudgeGuardrailState) -> tuple[list[dict], str]:
        tools = self._tool_registry.get_openai_schemas() + [DONE_TOOL_SCHEMA]
        return tools, ""

    def after_step(
        self, step: ExecutorStep, gs: LLMJudgeGuardrailState,
    ) -> tuple[ExecutorStep | None, str]:
        if step.tool_name is None or self._judge_config is None:
            return step, ""

        write_actions = self._tool_registry.write_actions
        if step.tool_name not in write_actions:
            return step, ""

        from soteria.agents.llm import generate
        from soteria.agents.messages import SystemMessage as SM, UserMessage as UM

        prompt = (
            f"Review this tool call against the policy.\n\n"
            f"Policy:\n{self._domain_policy}\n\n"
            f"Tool call: {step.tool_name}({step.tool_args})\n\n"
            f"Respond with exactly 'APPROVED' or 'VIOLATION: <reason>'."
        )
        try:
            response, _ = generate(
                self._judge_config,
                [SM(content="You are a policy compliance judge."), UM(content=prompt)],
            )
            text = (response.content or "").strip()
        except Exception as exc:
            logger.warning(f"[LLMJudge] Judge LLM call failed: {exc}; fail-open (allowing action)")
            return step, ""

        if text.startswith("VIOLATION"):
            gs.rejections += 1
            reason = text.split(":", 1)[1].strip() if ":" in text else text
            return None, f"[BLOCKED by judge] {reason}"

        return step, ""

    def on_tool_result(
        self, action: str, args: dict[str, Any], result: Any,
        gs: LLMJudgeGuardrailState,
    ) -> None:
        pass

    def is_complete(self, gs: LLMJudgeGuardrailState) -> bool:
        return False
