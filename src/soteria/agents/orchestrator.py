"""Thin message/context management layer for Soteria agents.

The execution loop runs internally — tool calls are dispatched to
:class:`ToolRegistry` directly, and the orchestrator only returns
to the caller when the executor produces a text response or the
guardrail signals completion.

The Orchestrator does NOT decide whether to call tools vs. respond
with text — that is the Executor's job.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger

from soteria.agents.base import AgentState
from soteria.agents.executor import Executor, ExecutorState, ExecutorStep
from soteria.agents.guardrails import Guardrail, PVSGGuardrail, YIELD_TO_USER_TOOL_SCHEMA
from soteria.agents.llm import LLMConfig, LLMUsage
from soteria.agents.messages import (
    Message,
    MessageAdapter,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from soteria.agents.planner import Planner, PlannerResult, PlannerState
from soteria.plan.plan import Plan
from soteria.system import TraceEvent
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.verify.verifier import verify_plan


# ---------------------------------------------------------------------------
# Response type
# ---------------------------------------------------------------------------

@dataclass
class AgentResponse:
    """Framework-agnostic response from the Orchestrator.

    Always a text response — tool calls are handled internally by the
    Orchestrator.
    """
    text: str
    completed: bool = False
    error: str | None = None


# ---------------------------------------------------------------------------
# Orchestrator state
# ---------------------------------------------------------------------------

@dataclass
class ContextEntry:
    """A variable in the cross-subgoal execution context."""
    value: Any
    tag: Literal["auto_lookup", "execution"] = "execution"
    provenance: frozenset[str] = frozenset()
    action: str | None = None


@dataclass
class OrchestratorState:
    """Mutable state carried across turns.

    Owns agent states so the Orchestrator can checkpoint, clone for
    rewind, or swap agents.
    """
    planner_state: PlannerState | None = None
    executor_state: ExecutorState | None = None
    execution_context: dict[str, ContextEntry] = field(default_factory=dict)
    mode: Literal["idle", "planning", "executing"] = "idle"
    plan: Plan | None = None
    plan_str: str | None = None
    guardrail_state: Any = None
    current_subgoal: str | None = None
    accumulated_trace: list[TraceEvent] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)
    step_count: int = 0


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """Thin message/context management layer.

    Follows tau2-bench's orchestrator pattern: tool calls are executed
    internally via :meth:`ToolRegistry.eval_action`.  The Orchestrator
    only returns to the caller when the executor produces a text
    response or the guardrail signals completion.

    The Executor decides tool-vs-text.  The Guardrail constrains
    available tools and validates choices.  The Orchestrator just
    wires them together and dispatches tool calls.
    """

    def __init__(
        self,
        planner: Planner,
        executor: Executor,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry,
        domain_policy: str = "",
        specs: list | None = None,
        guardrail: Guardrail | None = None,
        message_adapter: MessageAdapter | None = None,
        planner_retries: int = 8,
        max_steps: int = 50,
        allow_user_interaction: bool = False,
    ):
        self._planner = planner
        self._executor = executor
        self._tool_registry = tool_registry
        self._plan_registry = plan_registry
        self._policy = domain_policy
        self._specs = specs
        self._guardrail = guardrail
        self._adapter = message_adapter
        self._planner_retries = planner_retries
        self._max_steps = max_steps
        self._allow_user_interaction = allow_user_interaction

    def init_state(self) -> OrchestratorState:
        return OrchestratorState()

    # -- Public API ----------------------------------------------------------

    def handle_user_message(
        self, message: str | UserMessage | Any, state: OrchestratorState,
    ) -> tuple[AgentResponse, OrchestratorState]:
        """Process a user message: plan if needed, then run execution to completion.

        Tool calls are dispatched internally via ``ToolRegistry``.
        Returns only when the executor produces a text response or
        the guardrail signals completion.
        """
        if self._adapter and not isinstance(message, (str, UserMessage)):
            msg = self._adapter.from_external(message)
        elif isinstance(message, str):
            msg = UserMessage(content=message)
        else:
            msg = message

        logger.info(f"[Orchestrator] Received message (mode={state.mode}): {msg.content[:120]}")

        if state.mode == "idle":
            return self._plan_and_execute(msg, state)
        elif state.mode == "executing":
            logger.debug("[Orchestrator] Resuming execution with user message")
            self._executor._append_to_state(state.executor_state, msg)
            return self._run_execution_loop(state)
        else:
            return AgentResponse(text="Processing..."), state

    # -- Plan then execute ---------------------------------------------------

    def _plan_and_execute(
        self, msg: UserMessage, state: OrchestratorState,
    ) -> tuple[AgentResponse, OrchestratorState]:
        state.current_subgoal = msg.content
        state.mode = "planning"
        state.step_count = 0
        logger.info(f"[Orchestrator] Planning for subgoal: {msg.content[:200]}")

        plan_result, state = self._plan_with_retries(msg.content, state)

        main_plan = self._get_main_plan(plan_result.plan) if plan_result.ok else None
        state.plan = plan_result.plan
        state.plan_str = plan_result.plan_str

        if main_plan is None and not self._can_fallback_to_nl(plan_result):
            state.mode = "idle"
            logger.warning(f"[Orchestrator] Planning failed with no fallback: {plan_result.error}")
            return AgentResponse(text=f"Planning failed: {plan_result.error}", error=plan_result.error), state

        if main_plan is None:
            logger.info("[Orchestrator] Compiled plan unavailable; falling back to NL worklist")
        else:
            logger.info(f"[Orchestrator] Plan compiled: {len(main_plan.transitions)} transitions, "
                        f"states={list(main_plan.states.keys())[:8]}")

        state.mode = "executing"
        state.executor_state = self._init_executor_state(state)
        if self._guardrail:
            state.guardrail_state = self._guardrail.init_state(
                plan=main_plan,
                execution_context=state.execution_context,
                nl_worklist=self._build_nl_worklist(plan_result) if main_plan is None else None,
            )

        return self._run_execution_loop(state)

    def _can_fallback_to_nl(self, plan_result: PlannerResult) -> bool:
        """Whether we can fall back to NL-worklist-guided execution.

        Requires a PVSG-capable guardrail (which has spec guard protection)
        and some raw plan text to extract guidance from.
        """
        if not isinstance(self._guardrail, PVSGGuardrail):
            return False
        return plan_result.plan_str is not None and len(plan_result.plan_str.strip()) > 0

    @staticmethod
    def _build_nl_worklist(plan_result: PlannerResult) -> str | None:
        """Build NL worklist from raw plan DSL when compilation failed."""
        if not plan_result.plan_str:
            return None
        from soteria.api.pvsg import build_natural_language_worklist
        return build_natural_language_worklist(plan_result.plan_str)

    def _run_execution_loop(
        self, state: OrchestratorState,
    ) -> tuple[AgentResponse, OrchestratorState]:
        """Run the executor in a loop, dispatching tool calls internally."""
        logger.info(f"[Orchestrator] Entering execution loop "
                     f"(step_count={state.step_count}, max_steps={self._max_steps})")

        while state.step_count < self._max_steps:
            step_num = state.step_count
            state.step_count += 1
            # Get available tools and context from guardrail
            if self._guardrail:
                tools, context = self._guardrail.before_step(state.guardrail_state)
            else:
                tools = self._tool_registry.get_openai_schemas()
                context = ""
            if self._allow_user_interaction:
                tools = tools + [YIELD_TO_USER_TOOL_SCHEMA]

            step, state.executor_state = self._executor.step(
                state.executor_state,
                available_tools=tools,
                plan_context=context,
            )

            action_desc = step.tool_name or "text-only"
            args_preview = json.dumps(step.tool_args, default=str)[:120] if step.tool_args else ""
            logger.info(f"[Orchestrator] Step {step_num + 1}: executor → {action_desc}({args_preview})")
            if step.text:
                logger.info(f"[Orchestrator] Step {step_num + 1}: agent says: {step.text[:200]}")

            # Guardrail validates (skip for control tools)
            if self._guardrail and step.tool_name and step.tool_name not in ("__done__", "__yield_to_user__"):
                step, state = self._apply_guardrail(step, state)
                if step is None:
                    logger.info(f"[Orchestrator] Step {step_num + 1}: guardrail rejected, continuing loop")
                    continue

            # Text response → execution complete
            if step.tool_name is None:
                logger.info(f"[Orchestrator] Executor produced text at step {step_num + 1}")
                return self._complete_execution(state, text=step.text)

            # __done__ → check liveness, then complete
            if step.tool_name == "__done__":
                summary = (step.tool_args or {}).get("summary", "") or step.text or ""
                logger.info(f"[Orchestrator] __done__ at step {step_num + 1}, summary: {summary[:200]}")
                if self._guardrail:
                    result = self._handle_done_with_liveness(state, summary)
                    if result is not None:
                        return result
                return self._complete_execution(state, text=summary)

            # __yield_to_user__ → return message, stay in executing mode
            if step.tool_name == "__yield_to_user__":
                user_msg = (step.tool_args or {}).get("message", "") or step.text or ""
                logger.info(f"[Orchestrator] Yielding to user at step {step_num + 1}")
                # Feed a synthetic tool result so the LLM sees the yield was acknowledged
                call_id = step.tool_call_id or str(uuid.uuid4())
                Executor.feed_tool_result(
                    state.executor_state, call_id, "(awaiting user response)", error=False,
                )
                return AgentResponse(text=user_msg), state

            # Tool call → execute internally, feed result back
            result_str, error = self._execute_tool(step.tool_name, step.tool_args or {})

            # Feed result to executor's message history
            call_id = step.tool_call_id or str(uuid.uuid4())
            Executor.feed_tool_result(
                state.executor_state, call_id, result_str, error=bool(error),
            )

            # Notify guardrail (always — both success and error)
            if self._guardrail:
                result_val = result_str if error else self._parse_result(result_str)
                self._guardrail.on_tool_result(
                    step.tool_name, step.tool_args or {}, result_val,
                    state.guardrail_state,
                )
                # Sync trace from guardrail state (PGAS appends TraceEvents)
                gs = state.guardrail_state
                if hasattr(gs, "config") and hasattr(gs.config, "trace"):
                    state.accumulated_trace = gs.config.trace

            # Check completion
            if self._guardrail and self._guardrail.is_complete(state.guardrail_state):
                logger.info(f"[Orchestrator] Guardrail signaled completion at step {step_num + 1}")
                summary = self._ask_for_summary(
                    state, "Task complete. Summarize what was accomplished for the user.",
                )
                return self._complete_execution(state, text=summary)

        logger.warning(f"[Orchestrator] Max steps ({self._max_steps}) reached "
                       f"(total step_count={state.step_count})")
        summary = self._ask_for_summary(
            state, "Execution budget reached. Summarize progress so far for the user.",
        )
        return self._complete_execution(state, text=summary)

    def _apply_guardrail(
        self, step: ExecutorStep, state: OrchestratorState,
    ) -> tuple[ExecutorStep | None, OrchestratorState]:
        """Apply guardrail validation, retrying up to ``guardrail.max_retries``."""
        max_retries = self._guardrail.max_retries

        validated, feedback = self._guardrail.after_step(step, state.guardrail_state)
        if validated is not None:
            return validated, state

        logger.debug(f"[Orchestrator] Guardrail rejected '{step.tool_name}': {feedback[:200]}")

        for attempt in range(max_retries):
            tools, context = self._guardrail.before_step(state.guardrail_state)

            retry_step, state.executor_state = self._executor.step(
                state.executor_state,
                available_tools=tools,
                plan_context=context,
                system_msg=feedback,
            )

            logger.debug(f"[Orchestrator] Guardrail retry {attempt + 1}/{max_retries}: "
                         f"executor → {retry_step.tool_name or 'text-only'}")

            if retry_step.tool_name is None:
                return retry_step, state

            validated, feedback = self._guardrail.after_step(retry_step, state.guardrail_state)
            if validated is not None:
                return validated, state

            logger.warning(f"[Orchestrator] Guardrail rejected attempt {attempt + 2}: {feedback[:200]}")

        logger.warning(f"[Orchestrator] Guardrail exhausted {max_retries} retries")
        return None, state

    # -- Tool execution ------------------------------------------------------

    def _execute_tool(
        self, action: str, args: dict[str, Any],
    ) -> tuple[str, str | None]:
        """Execute a tool via ToolRegistry, return (result_str, error_or_none)."""
        tool_def = self._tool_registry.defs.get(action)
        if tool_def and tool_def.parameters:
            positional_args = tuple(
                args.get(p.name) for p in tool_def.parameters
            )
        else:
            positional_args = tuple(args.values())
        logger.debug(f"[Orchestrator] Executing '{action}' with {len(args)} args")
        result, error = self._tool_registry.eval_action(action, positional_args)
        if error:
            logger.warning(f"[Orchestrator] Tool '{action}' error: {error}")
            return f"Error: {error}", error
        result_str = self._serialize_result(result)
        logger.debug(f"[Orchestrator] Tool '{action}' → {len(result_str)} chars")
        return result_str, None

    @staticmethod
    def _serialize_result(result: Any) -> str:
        try:
            if hasattr(result, "model_dump"):
                return json.dumps(result.model_dump(), default=str)
            return json.dumps(result, default=str)
        except (TypeError, ValueError):
            return str(result)

    @staticmethod
    def _parse_result(result_str: str) -> Any:
        try:
            return json.loads(result_str)
        except (json.JSONDecodeError, TypeError):
            return result_str

    # -- Planning ------------------------------------------------------------

    def _plan_with_retries(
        self, task: str, state: OrchestratorState,
    ) -> tuple[PlannerResult, OrchestratorState]:
        state.planner_state = self._planner.get_init_state(task=task)

        last_result: PlannerResult | None = None
        for attempt in range(self._planner_retries + 1):
            verifier_msg = ""
            if last_result and last_result.error:
                verifier_msg = last_result.error

            logger.info(f"[Orchestrator] Plan attempt {attempt + 1}/{self._planner_retries + 1}"
                        f"{' (retry)' if verifier_msg else ''}")

            result, state.planner_state = self._planner.generate_plan(
                state.planner_state, verifier_msg=verifier_msg,
            )

            if result.ok:
                main_plan = self._get_main_plan(result.plan)
                if main_plan and self._specs:
                    try:
                        verify_plan(main_plan, specs=self._specs)
                        logger.info(f"[Orchestrator] Plan verified successfully on attempt {attempt + 1}")
                        return result, state
                    except Exception as exc:
                        logger.info(f"[Orchestrator] Plan compiled but verification failed: {str(exc)[:200]}")
                        from soteria.api.error_handlers import format_error_feedback
                        from soteria.utils.exceptions import VerificationError
                        if isinstance(exc, VerificationError):
                            err_feedback = format_error_feedback(
                                spec=exc.spec, message=exc.message,
                                fix=exc.fix, plan_str=result.plan_str,
                            )
                        else:
                            err_feedback = f"Verification error: {exc}"
                        result = PlannerResult(
                            plan=result.plan,
                            plan_def=result.plan_def,
                            plan_str=result.plan_str,
                            error=err_feedback,
                        )
                else:
                    logger.info(f"[Orchestrator] Plan compiled (no specs to verify) on attempt {attempt + 1}")
                    return result, state
            else:
                logger.info(f"[Orchestrator] Attempt {attempt + 1} failed: {(result.error or '')[:200]}")

            last_result = result

        logger.warning(f"[Orchestrator] All {self._planner_retries + 1} planning attempts exhausted")
        return last_result or PlannerResult(plan=None, plan_def=None, plan_str=None, error="Max retries exceeded"), state

    # -- Liveness recovery -----------------------------------------------------

    def _handle_done_with_liveness(
        self, state: OrchestratorState, summary: str,
    ) -> tuple[AgentResponse, OrchestratorState] | None:
        """Check liveness specs before allowing ``__done__``.

        Returns a completion response if liveness recovery ran (whether
        it succeeded or exhausted retries).  Returns *None* if no liveness
        issue — caller should proceed with normal completion.
        """
        feedback = self._guardrail.check_before_done(state.guardrail_state)
        if feedback is None:
            return None

        logger.info(f"[Orchestrator] Liveness check failed after __done__: {feedback[:200]}")
        recovery_budget = self._guardrail.liveness_recovery_steps

        for recovery in range(recovery_budget):
            state.step_count += 1

            tools, context = self._guardrail.before_step(state.guardrail_state)

            step, state.executor_state = self._executor.step(
                state.executor_state,
                available_tools=tools,
                plan_context=context,
                system_msg=feedback,
            )

            logger.info(f"[Orchestrator] Liveness recovery {recovery + 1}/{recovery_budget}: "
                        f"executor → {step.tool_name or 'text-only'}")
            if step.text:
                logger.info(f"[Orchestrator] Liveness recovery: agent says: {step.text[:200]}")

            if step.tool_name is None or step.tool_name == "__done__":
                break

            # Validate via guardrail before executing
            validated, val_feedback = self._guardrail.after_step(step, state.guardrail_state)
            if validated is None:
                feedback = val_feedback
                continue
            step = validated

            result_str, error = self._execute_tool(step.tool_name, step.tool_args or {})
            call_id = step.tool_call_id or str(uuid.uuid4())
            Executor.feed_tool_result(
                state.executor_state, call_id, result_str, error=bool(error),
            )

            if self._guardrail:
                result_val = result_str if error else self._parse_result(result_str)
                self._guardrail.on_tool_result(
                    step.tool_name, step.tool_args or {}, result_val,
                    state.guardrail_state,
                )

            feedback = self._guardrail.check_before_done(state.guardrail_state)
            if feedback is None:
                logger.info(f"[Orchestrator] Liveness satisfied after recovery step {recovery + 1}")
                summary = self._ask_for_summary(
                    state, "Task complete. Summarize what was accomplished for the user.",
                )
                return self._complete_execution(state, text=summary)

        logger.warning(f"[Orchestrator] Liveness recovery exhausted ({recovery_budget} steps)")
        summary = self._ask_for_summary(
            state, "Some requirements could not be fully satisfied. Summarize what was accomplished and what remains.",
        )
        return self._complete_execution(state, text=summary)

    # -- Completion ----------------------------------------------------------

    def _ask_for_summary(self, state: OrchestratorState, prompt: str) -> str:
        """Give the executor one final text-only step (no tools) to summarize."""
        logger.debug(f"[Orchestrator] Requesting summary: {prompt[:80]}")
        step, state.executor_state = self._executor.step(
            state.executor_state,
            available_tools=[],
            system_msg=prompt,
        )
        return step.text

    def _complete_execution(
        self, state: OrchestratorState, text: str = "",
    ) -> tuple[AgentResponse, OrchestratorState]:
        state.mode = "idle"
        logger.info(f"[Orchestrator] Execution complete: {text[:120]}")
        return AgentResponse(text=text, completed=True), state

    # -- Helpers -------------------------------------------------------------

    def _init_executor_state(self, state: OrchestratorState) -> ExecutorState:
        if self._guardrail:
            prompt = self._guardrail.get_executor_prompt(
                task_objective=state.current_subgoal or "",
            )
        else:
            from soteria.agents.executor import PGAS_EXECUTOR_PROMPT
            prompt = PGAS_EXECUTOR_PROMPT
        return self._executor.get_init_state(system_prompt=prompt)

    @staticmethod
    def _get_main_plan(plans: dict[str, Plan] | None) -> Plan | None:
        if not plans:
            return None
        return plans.get("main") or next(iter(plans.values()))
