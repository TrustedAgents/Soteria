"""SoteriaAgent — generic plan-guarded conversational agent.

Provides per-sub-goal planning and PGAS execution in a step-and-yield
pattern.  The agent identifies sub-goals from user messages, generates
and verifies a small plan for each, and executes it via PGAS — yielding
tool calls back to the caller whenever external execution is needed.

This module is framework-agnostic: it defines a generic response type
(:class:`AgentResponse`) and delegates message-format translation to
subclasses or wrappers (e.g. a tau2-bench adapter).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from loguru import logger

from soteria.api.agent import (
    AgentLoop,
    Telemetry,
    _ExecutorAgent,
    _var_aware_parse_call,
)
from soteria.api.executor import Executor
from soteria.plan.annotation import Auto
from soteria.plan.plan import Plan
from soteria.plan.transition import Val
from soteria.system import PGAS, Halt, Rule, SystemConfig, TraceEvent
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.utils.exceptions import VerificationError
from soteria.verify.language.core import Spec


# ---------------------------------------------------------------------------
# Step-and-yield sentinel
# ---------------------------------------------------------------------------

class _ToolCallYield(Exception):
    """Raised inside ``eval_action`` to suspend PGAS and yield the pending
    tool call back to the caller."""

    def __init__(self, action: str, args: tuple[Val, ...]) -> None:
        self.action = action
        self.args = args


# ---------------------------------------------------------------------------
# Arg format bridging
# ---------------------------------------------------------------------------

def positional_to_named(
    action: str,
    args: tuple[Val, ...],
    tool_registry: ToolRegistry,
) -> dict[str, Any]:
    """Convert PGAS positional args to a named-args dict."""
    tool_def = tool_registry.defs.get(action)
    if tool_def is None:
        raise ValueError(f"Unknown tool: {action}")
    params = tool_def.parameters
    result = {}
    for i, param in enumerate(params):
        if i < len(args):
            result[param.name] = args[i]
    return result


def named_to_positional(
    action: str,
    kwargs: dict[str, Any],
    tool_registry: ToolRegistry,
) -> tuple[Val, ...]:
    """Convert a named-args dict to PGAS positional args."""
    tool_def = tool_registry.defs.get(action)
    if tool_def is None:
        raise ValueError(f"Unknown tool: {action}")
    params = tool_def.parameters
    return tuple(kwargs.get(p.name) for p in params)


# ---------------------------------------------------------------------------
# Generic response types
# ---------------------------------------------------------------------------

class AgentResponseKind(str, Enum):
    """Discriminator for :class:`AgentResponse`."""
    TEXT = "text"
    TOOL_CALL = "tool_call"


@dataclass
class AgentResponse:
    """Framework-agnostic response from the agent.

    Exactly one of *text* or *tool_call* semantics is active per instance:

    * ``kind == TEXT``: *text* is the agent's reply to the user.
    * ``kind == TOOL_CALL``: *tool_name*, *tool_args*, *tool_call_id* describe
      the tool invocation that the caller must execute and feed back.
    """
    kind: AgentResponseKind
    text: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_call_id: str | None = None


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

@dataclass
class SoteriaAgentState:
    """Mutable state carried across conversational turns."""

    # System instruction (set once at init, includes policy)
    system_prompt: str = ""

    # Conversation history (stored as plain dicts for framework independence)
    messages: list[dict[str, Any]] = field(default_factory=list)

    # Execution mode
    mode: Literal["conversation", "executing"] = "conversation"

    # Active PGAS execution (only set during "executing" mode)
    pgas: PGAS | None = None
    pgas_config: SystemConfig | None = None
    executor_agent: _ExecutorAgent | None = None
    plan: Plan | None = None

    # Pending tool call waiting for external result
    pending_action: str | None = None
    pending_args: tuple[Val, ...] | None = None
    pending_tool_call_id: str | None = None

    # Trace accumulation across sub-goals
    accumulated_trace: list[TraceEvent] = field(default_factory=list)
    subgoal_count: int = 0

    # Telemetry
    telemetry: Telemetry = field(default_factory=Telemetry)


# ---------------------------------------------------------------------------
# SoteriaAgent
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM_PROMPT = """\
You are a customer service agent following domain policy.
In each turn you can either send a message to the user or make a tool call.
You cannot do both at the same time.

When a user makes a request, identify the specific sub-goal (e.g., cancel a
reservation, modify a flight, check status) and state it clearly so the
planning system can generate a verified plan for it.

Always follow the policy. Always make sure you generate valid JSON only.

<policy>
{policy}
</policy>
"""

_SUBGOAL_EXTRACTION_INSTRUCTIONS = """\
You are a customer service agent. Given the conversation so far, identify
the user's current actionable sub-goal. An actionable sub-goal is a specific
request that requires tool calls (e.g., cancel reservation, modify flight,
check status). If the user is just chatting, asking a question that doesn't
need tools, or has no clear request, set is_actionable to False.
Include any relevant details like user IDs, reservation IDs, etc. in the
sub-goal description.
"""

_TEXT_REPLY_INSTRUCTIONS = """\
You are a customer service agent. Generate a helpful reply to the user
based on the conversation. If the user's request is unclear, ask for
clarification. If there's nothing more to do, politely wrap up the
conversation.
"""


class SoteriaAgent:
    """Plan-guarded conversational agent.

    Framework-agnostic core that:
    - Identifies sub-goals from user messages
    - Generates and verifies a small plan per sub-goal via Soteria's Planner
    - Executes the plan via PGAS, yielding tool calls as :class:`AgentResponse`

    Subclasses or wrappers translate between the generic
    :class:`AgentResponse` and framework-specific message types.
    """

    def __init__(
        self,
        *,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry,
        domain_policy: str,
        specs: list[Spec] | None = None,
        policy_desc: str | None = None,
        planner_lm: Any | None = None,
        executor_lm: Any | None = None,
        decomposer_lm: Any | None = None,
        use_decomposer: bool = False,
        plan_retries: int = 5,
        unrolling_bound: int = 2,
    ) -> None:
        self.tool_registry = tool_registry
        self.plan_registry = plan_registry
        self.domain_policy = domain_policy
        self.specs = specs or []
        self.policy_desc = policy_desc or domain_policy
        self.plan_retries = plan_retries

        self._system_prompt = _DEFAULT_SYSTEM_PROMPT.format(policy=self.policy_desc)

        # AgentLoop for plan generation
        self._agent_loop = AgentLoop(
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            specs=self.specs,
            policy_desc=self.policy_desc,
            planner_lm=planner_lm,
            executor_lm=executor_lm,
            decomposer_lm=decomposer_lm,
            use_decomposer=use_decomposer,
            unrolling_bound=unrolling_bound,
        )

        # Executor for PGAS
        self._executor = Executor(lm=executor_lm)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def init_state(self) -> SoteriaAgentState:
        """Create a fresh agent state with the system prompt baked in."""
        return SoteriaAgentState(system_prompt=self._system_prompt)

    def handle_user_message(
        self,
        text: str,
        state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Process a user message: identify sub-goal, plan, start PGAS.

        Called when the agent is in *conversation* mode.
        """
        state.messages.append({"role": "user", "content": text})

        subgoal = self._extract_subgoal(state)
        if subgoal is None:
            reply = self._generate_text_reply(state)
            return reply, state

        logger.info(f"[SoteriaAgent] Identified sub-goal: {subgoal}")
        state.subgoal_count += 1

        # Generate and verify a plan for this sub-goal
        try:
            self._agent_loop.reset()
            plans = self._agent_loop.make_plan(
                task=subgoal, num_retries=self.plan_retries,
            )
            plan = plans.get("main") or next(iter(plans.values()))
        except VerificationError as e:
            logger.warning(f"[SoteriaAgent] Plan generation failed: {e}")
            resp = AgentResponse(
                kind=AgentResponseKind.TEXT,
                text=f"I'm sorry, but I'm unable to process that request. {e}",
            )
            state.messages.append({"role": "assistant", "content": resp.text})
            return resp, state
        except Exception as e:
            logger.error(f"[SoteriaAgent] Unexpected planning error: {e}")
            resp = AgentResponse(
                kind=AgentResponseKind.TEXT,
                text=(
                    "I apologize, but I encountered an error processing your request. "
                    "Let me transfer you to a human agent for assistance."
                ),
            )
            state.messages.append({"role": "assistant", "content": resp.text})
            return resp, state

        # Initialize PGAS
        self._init_pgas(state, plan, subgoal)
        state.mode = "executing"

        return self._step_until_yield(state)

    def handle_tool_result(
        self,
        result: Any,
        error: bool,
        state: SoteriaAgentState,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Feed a tool execution result back into PGAS and continue.

        Called when the agent is in *executing* mode, after the caller
        has executed the tool call from the previous :class:`AgentResponse`.
        """
        assert state.pgas is not None
        assert state.pgas_config is not None
        assert state.pending_action is not None

        # Coerce the result to the expected type if it's a plain dict or
        # list of dicts.  External tool execution (e.g. tau2-bench
        # Environment) returns JSON-parsed dicts, but PGAS postcondition
        # checking needs typed DataModel (Pydantic) instances for Z3
        # conversion.
        if not error and isinstance(result, (dict, list)):
            result = self._coerce_tool_result(state.pending_action, result)

        # Install eval_action that returns the cached result
        if error:
            state.pgas.eval_action = lambda _f, _a: (None, str(result))
        else:
            state.pgas.eval_action = lambda _f, _a: (result, None)

        # Clear pending
        state.pending_action = None
        state.pending_args = None
        state.pending_tool_call_id = None

        # Step PGAS once to process the pending action with the cached result
        step_result = self._step_pgas_once(state)

        if step_result is None:
            return self._abort_execution(state, "Internal execution error")

        if isinstance(step_result, Halt):
            return self._handle_halt(state, step_result)

        state.pgas_config = step_result

        # Sync executor agent
        if state.executor_agent is not None:
            state.executor_agent.current_label = step_result.plan_id.label
            state.executor_agent.context = step_result.plan_id.context

        # Re-install deferred eval_action for future steps
        state.pgas.eval_action = _make_deferred_eval_action()

        return self._step_until_yield(state)

    def get_accumulated_trace(self, state: SoteriaAgentState) -> list[TraceEvent]:
        """Return the accumulated trace across all sub-goals."""
        return list(state.accumulated_trace)

    def _coerce_tool_result(self, action: str, result: Any) -> Any:
        """Coerce a plain dict/list to the tool's expected return type.

        PGAS postcondition checking requires typed DataModel instances
        (Pydantic models) for Z3 conversion.  When tool results arrive
        as JSON-parsed dicts (e.g. from an external Environment), this
        method reconstructs the expected Pydantic model.
        """
        tool_def = self.tool_registry.defs.get(action)
        if tool_def is None or tool_def.contract_def is None:
            return result
        result_type = tool_def.contract_def.result_type
        if result_type is None:
            return result
        # Direct Pydantic model: dict -> Model.model_validate(dict)
        if isinstance(result, dict) and hasattr(result_type, 'model_validate'):
            try:
                return result_type.model_validate(result)
            except Exception as e:
                logger.debug(f"[SoteriaAgent] Could not coerce {action} result "
                             f"to {result_type.__name__}: {e}")
        # List of dicts -> list of Pydantic models
        if isinstance(result, list) and result:
            import typing
            origin = getattr(result_type, '__origin__', None)
            if origin is list:
                args = typing.get_args(result_type)
                if args and hasattr(args[0], 'model_validate'):
                    elem_type = args[0]
                    try:
                        return [
                            elem_type.model_validate(item) if isinstance(item, dict) else item
                            for item in result
                        ]
                    except Exception as e:
                        logger.debug(f"[SoteriaAgent] Could not coerce {action} "
                                     f"list result to list[{elem_type.__name__}]: {e}")
        return result

    # ------------------------------------------------------------------
    # PGAS initialisation
    # ------------------------------------------------------------------

    def _init_pgas(
        self,
        state: SoteriaAgentState,
        plan: Plan,
        subgoal: str,
    ) -> None:
        """Initialise a fresh PGAS instance for a sub-goal plan."""
        state.plan = plan
        state.executor_agent = _ExecutorAgent(
            self._executor, plan, plan.initial_label,
            dict(plan.concrete_initial_ctx),
        )

        state.pgas = PGAS(
            plan=plan,
            policy=lambda _l, _f, _a: Auto(),
            parse_call=_var_aware_parse_call,
            eval_action=_make_deferred_eval_action(),
            err_tool_call=lambda f, args, reason: (
                f"Error calling {f}({args}): {reason}."
            ),
            err_guard=lambda f, val: (
                f"Postcondition violated for {f}: result={val}"
            ),
            continue_prompt=lambda label, sigma: (
                f"Continue from state '{label}'. "
                f"Variables: {sigma}. "
                f"You *must* choose an available action to proceed."
            ),
            tool_registry=self.tool_registry,
            agent_output_hook=lambda output: logger.info(f"[Executor] {output.text}"),
            plan_registry=self.plan_registry,
        )

        preamble = f"Task: {subgoal}"
        state.pgas_config = state.pgas.initial_config(
            state.executor_agent, {}, preamble,
        )

    # ------------------------------------------------------------------
    # PGAS stepping
    # ------------------------------------------------------------------

    def _step_pgas_once(
        self, state: SoteriaAgentState
    ) -> SystemConfig | Halt | None:
        """Execute a single PGAS step.

        Only called from :meth:`handle_tool_result` where ``eval_action``
        returns a cached result.  ``_ToolCallYield`` is re-raised (it
        should not fire here, but must not be swallowed).
        """
        try:
            return state.pgas.step(state.pgas_config)
        except _ToolCallYield:
            raise
        except Exception as e:
            logger.error(f"[SoteriaAgent] PGAS step error: {e}")
            return None

    def _step_until_yield(
        self, state: SoteriaAgentState
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Step PGAS repeatedly until a tool call yield, acceptance, halt, or
        text-only output.

        After each step, checks the last trace event:
        - ``Rule.STEP`` means the executor produced text without a tool call.
          This text is surfaced as an ``AgentResponseKind.TEXT`` so the outer
          conversational loop can relay it (e.g., clarification requests).
        - ``_ToolCallYield`` means a tool call is pending — yield it.
        - Terminal states (accepting / halting / Halt) end the sub-goal.
        """
        max_internal_steps = 50
        pgas = state.pgas
        config = state.pgas_config

        for _ in range(max_internal_steps):
            if pgas.is_accepting(config):
                return self._handle_acceptance(state)
            if pgas.is_halting(config):
                return self._handle_halt(state, None)

            try:
                result = pgas.step(config)
            except _ToolCallYield as yield_exc:
                return self._yield_tool_call(
                    state, yield_exc.action, yield_exc.args,
                )

            if isinstance(result, Halt):
                return self._handle_halt(state, result)

            config = result
            state.pgas_config = config

            if state.executor_agent is not None:
                state.executor_agent.current_label = config.plan_id.label
                state.executor_agent.context = config.plan_id.context

            # Detect text-only executor output (Rule 1: Step).
            # The executor produced a response without a tool call — surface
            # it so the conversational loop can relay it to the user.
            if config.trace and config.trace[-1].rule == Rule.STEP:
                text = self._extract_last_output_text(config)
                if text:
                    logger.info(f"[SoteriaAgent] Text-only step: {text[:100]}")
                    resp = AgentResponse(kind=AgentResponseKind.TEXT, text=text)
                    state.messages.append({"role": "assistant", "content": text})
                    return resp, state

        logger.warning("[SoteriaAgent] Internal step limit exceeded")
        return self._abort_execution(state, "Step limit exceeded")

    @staticmethod
    def _extract_last_output_text(config: SystemConfig) -> str | None:
        """Extract the text from the most recent executor output, if any."""
        if not config.output_history:
            return None
        last_output = config.output_history[0]  # most recent first
        # ToolCallPrediction has a .text attribute
        if hasattr(last_output, 'text') and last_output.text:
            return last_output.text
        if isinstance(last_output, str):
            return last_output
        return None

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------

    def _yield_tool_call(
        self,
        state: SoteriaAgentState,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        """Build an :class:`AgentResponse` for a tool call."""
        named_args = positional_to_named(action, args, self.tool_registry)
        serialized_args = serialize_args(named_args)
        tool_call_id = str(uuid.uuid4())[:8]

        state.pending_action = action
        state.pending_args = args
        state.pending_tool_call_id = tool_call_id

        resp = AgentResponse(
            kind=AgentResponseKind.TOOL_CALL,
            tool_name=action,
            tool_args=serialized_args,
            tool_call_id=tool_call_id,
        )
        return resp, state

    def _handle_acceptance(
        self, state: SoteriaAgentState
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        logger.info(f"[SoteriaAgent] Sub-goal {state.subgoal_count} completed (accepted)")
        if state.pgas_config is not None:
            state.accumulated_trace.extend(state.pgas_config.trace)
        self._clear_pgas(state)

        resp = AgentResponse(
            kind=AgentResponseKind.TEXT,
            text="I've completed that for you. Is there anything else I can help with?",
        )
        state.messages.append({"role": "assistant", "content": resp.text})
        return resp, state

    def _handle_halt(
        self,
        state: SoteriaAgentState,
        halt: Halt | None,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        logger.info(f"[SoteriaAgent] Sub-goal {state.subgoal_count} halted")
        trace = halt.trace if halt is not None else (
            state.pgas_config.trace if state.pgas_config else []
        )
        state.accumulated_trace.extend(trace)
        self._clear_pgas(state)

        resp = AgentResponse(
            kind=AgentResponseKind.TEXT,
            text=(
                "I'm sorry, but I'm unable to complete that request based on our "
                "current policies. Is there anything else I can help you with?"
            ),
        )
        state.messages.append({"role": "assistant", "content": resp.text})
        return resp, state

    def _abort_execution(
        self,
        state: SoteriaAgentState,
        reason: str,
    ) -> tuple[AgentResponse, SoteriaAgentState]:
        logger.error(f"[SoteriaAgent] Aborting execution: {reason}")
        if state.pgas_config is not None:
            state.accumulated_trace.extend(state.pgas_config.trace)
        self._clear_pgas(state)

        resp = AgentResponse(
            kind=AgentResponseKind.TEXT,
            text=(
                "I apologize for the inconvenience. Let me transfer you to a human "
                "agent who can assist you further."
            ),
        )
        state.messages.append({"role": "assistant", "content": resp.text})
        return resp, state

    def _clear_pgas(self, state: SoteriaAgentState) -> None:
        state.mode = "conversation"
        state.pgas = None
        state.pgas_config = None
        state.executor_agent = None
        state.plan = None

    # ------------------------------------------------------------------
    # Sub-goal extraction
    # ------------------------------------------------------------------

    def _extract_subgoal(self, state: SoteriaAgentState) -> str | None:
        """Extract the current actionable sub-goal from conversation history."""
        import dspy

        conv_parts = []
        for msg in state.messages[-10:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                conv_parts.append(f"User: {content}")
            elif role == "assistant" and content:
                conv_parts.append(f"Agent: {content}")
        conversation = "\n".join(conv_parts)

        if not conversation.strip():
            return None

        extract = dspy.Predict(
            dspy.Signature(
                "conversation: str -> subgoal: str, is_actionable: bool",
            ).with_instructions(
                state.system_prompt + "\n\n" + _SUBGOAL_EXTRACTION_INSTRUCTIONS
            ),
        )

        try:
            result = extract(conversation=conversation)
            is_actionable = str(result.is_actionable).lower() in ("true", "yes", "1")
            if is_actionable and result.subgoal.strip():
                return result.subgoal.strip()
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Sub-goal extraction failed: {e}")

        return None

    def _generate_text_reply(
        self, state: SoteriaAgentState
    ) -> AgentResponse:
        """Generate a text reply when no actionable sub-goal is found."""
        import dspy

        conv_parts = []
        for msg in state.messages[-10:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                conv_parts.append(f"User: {content}")
            elif role == "assistant" and content:
                conv_parts.append(f"Agent: {content}")
        conversation = "\n".join(conv_parts)

        reply_gen = dspy.Predict(
            dspy.Signature(
                "conversation: str -> reply: str",
            ).with_instructions(
                state.system_prompt + "\n\n" + _TEXT_REPLY_INSTRUCTIONS
            ),
        )

        try:
            result = reply_gen(conversation=conversation)
            content = result.reply.strip()
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Text reply generation failed: {e}")
            content = "How can I help you today?"

        resp = AgentResponse(kind=AgentResponseKind.TEXT, text=content)
        state.messages.append({"role": "assistant", "content": content})
        return resp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_deferred_eval_action():
    """Create an ``eval_action`` that raises :class:`_ToolCallYield`.

    ``noop`` is handled internally (returns 0, matching the registered
    noop tool) so it never reaches the external Environment.
    """
    def _deferred(action: str, args: tuple[Val, ...]):
        if action == "noop":
            return (0, None)
        raise _ToolCallYield(action, args)
    return _deferred


def serialize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Ensure args are JSON-serializable."""
    return {k: _serialize_val(v) for k, v in args.items()}


def _serialize_val(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_serialize_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _serialize_val(vv) for k, vv in v.items()}
    if hasattr(v, 'model_dump'):
        return v.model_dump()
    if hasattr(v, '__dict__'):
        return {k: _serialize_val(vv) for k, vv in v.__dict__.items()}
    return str(v)
