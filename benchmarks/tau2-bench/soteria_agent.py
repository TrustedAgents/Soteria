"""SoteriaAgent — plan-guarded agent for the tau2-bench orchestrator.

Implements tau2-bench's HalfDuplexAgent interface. Internally uses Soteria's
per-sub-goal Planner + PGAS execution in a step-and-yield pattern: PGAS is
stepped until it needs a tool executed, at which point control yields back
to the orchestrator (which routes the tool call through the Environment).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

import z3
from loguru import logger
from pydantic import BaseModel

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

from soteria.api.agent import (
    AgentLoop,
    AgentResult,
    Telemetry,
    _ExecutorAgent,
    _get_lm,
    _sum_usage,
    _var_aware_parse_call,
    create_lm,
)
from soteria.api.executor import Executor, ToolCallPrediction
from soteria.plan.annotation import Ann, Auto
from soteria.plan.plan import Plan
from soteria.plan.transition import ConcreteState, Val, Var
from soteria.system import PGAS, Halt, PlanID, Rule, SystemConfig, TraceEvent
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.utils.exceptions import VerificationError
from soteria.verify.language.core import Spec


# ---------------------------------------------------------------------------
# Step-and-yield sentinel
# ---------------------------------------------------------------------------

class _ToolCallYield(Exception):
    """Raised inside ``eval_action`` to suspend PGAS and yield the pending
    tool call back to the orchestrator."""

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
    """Convert PGAS positional args to tau2-bench named args dict."""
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
    """Convert tau2-bench named args dict to PGAS positional args."""
    tool_def = tool_registry.defs.get(action)
    if tool_def is None:
        raise ValueError(f"Unknown tool: {action}")
    params = tool_def.parameters
    return tuple(kwargs.get(p.name) for p in params)


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

@dataclass
class SoteriaAgentState:
    """Mutable state carried across orchestrator turns."""

    system_messages: list[SystemMessage]
    messages: list[Message]

    # Execution mode
    mode: Literal["conversation", "executing"] = "conversation"

    # Active PGAS execution (only set during "executing" mode)
    pgas: PGAS | None = None
    pgas_config: SystemConfig | None = None
    executor_agent: _ExecutorAgent | None = None
    plan: Plan | None = None

    # Pending tool call waiting for Environment result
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

STOP_TOKEN = "###STOP###"

CONVERSATION_SYSTEM_PROMPT = """\
You are a customer service agent following domain policy.
In each turn you can either send a message to the user or make a tool call.
You cannot do both at the same time.

When a user makes a request, identify the specific sub-goal (e.g., cancel a
reservation, modify a flight, check status) and state it clearly so the
planning system can generate a verified plan for it.

Always follow the policy. Always make sure you generate valid JSON only.
"""


class SoteriaAgent(HalfDuplexAgent[SoteriaAgentState]):
    """Plan-guarded agent that integrates with the tau2-bench orchestrator.

    Internally:
    - Identifies sub-goals from user messages
    - Generates and verifies a small plan per sub-goal via Soteria's Planner
    - Executes the plan via PGAS, yielding tool calls back to the orchestrator
    """

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry,
        specs: list[Spec] | None = None,
        policy_desc: str | None = None,
        planner_lm: Any | None = None,
        executor_lm: Any | None = None,
        decomposer_lm: Any | None = None,
        use_decomposer: bool = False,
        plan_retries: int = 5,
        unrolling_bound: int = 2,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)

        self.tool_registry = tool_registry
        self.plan_registry = plan_registry
        self.specs = specs or []
        self.policy_desc = policy_desc or domain_policy
        self.plan_retries = plan_retries
        self.unrolling_bound = unrolling_bound

        # Build the AgentLoop (used for make_plan)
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

        # Executor for PGAS (uses executor_lm if provided)
        self._executor = Executor(lm=executor_lm)

    # ------------------------------------------------------------------
    # HalfDuplexAgent interface
    # ------------------------------------------------------------------

    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> SoteriaAgentState:
        if message_history is None:
            message_history = []
        return SoteriaAgentState(
            system_messages=[
                SystemMessage(
                    role="system",
                    content=f"{CONVERSATION_SYSTEM_PROMPT}\n<policy>\n{self.domain_policy}\n</policy>",
                )
            ],
            messages=list(message_history),
        )

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: SoteriaAgentState,
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        if state.mode == "executing":
            return self._resume_execution(message, state)
        else:
            return self._handle_conversation(message, state)

    @classmethod
    def is_stop(cls, message: AssistantMessage) -> bool:
        if message.content is None:
            return False
        return STOP_TOKEN in message.content

    # ------------------------------------------------------------------
    # Conversation mode: identify sub-goal, plan, start execution
    # ------------------------------------------------------------------

    def _handle_conversation(
        self,
        message: ValidAgentInputMessage,
        state: SoteriaAgentState,
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Process a user message: identify sub-goal, generate plan, start PGAS."""
        # Append incoming message to history
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        # Extract the user's request from conversation history
        subgoal = self._extract_subgoal(state)
        if subgoal is None:
            # No actionable sub-goal — generate a text reply asking for
            # clarification or ending the conversation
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
            # If planning fails, respond with text explaining the issue
            msg = AssistantMessage.text(
                f"I'm sorry, but I'm unable to process that request. {e}"
            )
            state.messages.append(msg)
            return msg, state
        except Exception as e:
            logger.error(f"[SoteriaAgent] Unexpected planning error: {e}")
            msg = AssistantMessage.text(
                "I apologize, but I encountered an error processing your request. "
                "Let me transfer you to a human agent for assistance."
            )
            state.messages.append(msg)
            return msg, state

        # Initialize PGAS for this sub-goal
        state.plan = plan
        state.executor_agent = _ExecutorAgent(
            self._executor, plan, plan.initial_label,
            dict(plan.concrete_initial_ctx),
        )

        def _deferred_eval_action(
            action: str, args: tuple[Val, ...]
        ) -> tuple[Val, None] | tuple[None, str]:
            raise _ToolCallYield(action, args)

        state.pgas = PGAS(
            plan=plan,
            policy=lambda _l, _f, _a: Auto(),
            parse_call=_var_aware_parse_call,
            eval_action=_deferred_eval_action,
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

        # Build enriched task prompt for the executor
        preamble = f"Task: {subgoal}"
        state.pgas_config = state.pgas.initial_config(
            state.executor_agent, {}, preamble,
        )

        state.mode = "executing"

        # Step PGAS until first tool call (or completion)
        return self._step_until_yield(state)

    # ------------------------------------------------------------------
    # Executing mode: feed tool result, continue PGAS
    # ------------------------------------------------------------------

    def _resume_execution(
        self,
        message: ValidAgentInputMessage,
        state: SoteriaAgentState,
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Resume PGAS execution after receiving a tool result from Environment."""
        assert state.pgas is not None
        assert state.pgas_config is not None
        assert state.pending_action is not None

        # Extract tool result from tau2-bench message
        if isinstance(message, MultiToolMessage):
            # Use the first tool message (we send one tool call at a time)
            tool_msg = message.tool_messages[0]
        elif isinstance(message, ToolMessage):
            tool_msg = message
        else:
            # Unexpected message type during execution — treat as error
            logger.warning(f"[SoteriaAgent] Unexpected message in executing mode: {type(message)}")
            state.mode = "conversation"
            state.pgas = None
            state.pgas_config = None
            state.pending_action = None
            state.pending_args = None
            if isinstance(message, UserMessage):
                state.messages.append(message)
            return self._handle_conversation(message, state)

        # Parse tool result
        result_content = tool_msg.content
        try:
            result_val = json.loads(result_content) if isinstance(result_content, str) else result_content
        except (json.JSONDecodeError, TypeError):
            result_val = result_content

        is_error = tool_msg.error

        # Replace eval_action with one that returns the cached result
        action_name = state.pending_action
        if is_error:
            state.pgas.eval_action = lambda _f, _a: (None, str(result_val))
        else:
            state.pgas.eval_action = lambda _f, _a: (result_val, None)

        # Clear pending
        state.pending_action = None
        state.pending_args = None
        state.pending_tool_call_id = None

        # Step PGAS (the pending action will be re-processed with the cached result)
        result = self._step_pgas_once(state)

        if result is None:
            # Step failed unexpectedly — abort execution
            return self._abort_execution(state, "Internal execution error")

        if isinstance(result, Halt):
            return self._handle_halt(state, result)

        state.pgas_config = result

        # Keep executor agent in sync
        if state.executor_agent is not None:
            state.executor_agent.current_label = result.plan_id.label
            state.executor_agent.context = result.plan_id.context

        # Re-install the deferred eval_action for future steps
        def _deferred_eval_action(
            action: str, args: tuple[Val, ...]
        ) -> tuple[Val, None] | tuple[None, str]:
            raise _ToolCallYield(action, args)
        state.pgas.eval_action = _deferred_eval_action

        # Continue stepping until next yield or completion
        return self._step_until_yield(state)

    # ------------------------------------------------------------------
    # PGAS stepping helpers
    # ------------------------------------------------------------------

    def _step_pgas_once(
        self, state: SoteriaAgentState
    ) -> SystemConfig | Halt | None:
        """Execute a single PGAS step. Returns new config, Halt, or None on error."""
        try:
            return state.pgas.step(state.pgas_config)
        except Exception as e:
            logger.error(f"[SoteriaAgent] PGAS step error: {e}")
            return None

    def _step_until_yield(
        self, state: SoteriaAgentState
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Step PGAS repeatedly until a tool call yield, acceptance, or halt.

        This is the core step-and-yield loop. On each iteration:
        - If PGAS is at an accepting state → sub-goal done, return text
        - If PGAS is at a halting state → sub-goal failed, return text
        - Call pgas.step() which may raise _ToolCallYield → return tool call
        - Otherwise continue stepping
        """
        max_internal_steps = 50  # safety limit
        pgas = state.pgas
        config = state.pgas_config

        for _ in range(max_internal_steps):
            # Check terminal states
            if pgas.is_accepting(config):
                return self._handle_acceptance(state)
            if pgas.is_halting(config):
                return self._handle_halt(state, None)

            try:
                result = pgas.step(config)
            except _ToolCallYield as yield_exc:
                # PGAS wants to execute a tool — yield to orchestrator
                return self._yield_tool_call(
                    state, yield_exc.action, yield_exc.args,
                )

            if isinstance(result, Halt):
                return self._handle_halt(state, result)

            config = result
            state.pgas_config = config

            # Keep executor agent in sync
            if state.executor_agent is not None:
                state.executor_agent.current_label = config.plan_id.label
                state.executor_agent.context = config.plan_id.context

        # Step limit exceeded
        logger.warning("[SoteriaAgent] Internal step limit exceeded")
        return self._abort_execution(state, "Step limit exceeded")

    # ------------------------------------------------------------------
    # Yield / terminal state handlers
    # ------------------------------------------------------------------

    def _yield_tool_call(
        self,
        state: SoteriaAgentState,
        action: str,
        args: tuple[Val, ...],
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Convert a PGAS tool call into a tau2-bench AssistantMessage with tool_calls."""
        # Convert positional args to named dict
        named_args = positional_to_named(action, args, self.tool_registry)
        # Serialize args for tau2-bench (must be JSON-serializable)
        serialized_args = _serialize_args(named_args)

        tool_call_id = str(uuid.uuid4())[:8]
        tool_call = ToolCall(
            id=tool_call_id,
            name=action,
            arguments=serialized_args,
            requestor="assistant",
        )

        state.pending_action = action
        state.pending_args = args
        state.pending_tool_call_id = tool_call_id

        msg = AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[tool_call],
        )
        state.messages.append(msg)
        return msg, state

    def _handle_acceptance(
        self, state: SoteriaAgentState
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Sub-goal plan reached accepting state."""
        logger.info(f"[SoteriaAgent] Sub-goal {state.subgoal_count} completed (accepted)")

        # Accumulate trace
        if state.pgas_config is not None:
            state.accumulated_trace.extend(state.pgas_config.trace)

        # Clean up PGAS state
        state.mode = "conversation"
        state.pgas = None
        state.pgas_config = None
        state.executor_agent = None
        state.plan = None

        # Generate a summary response
        msg = AssistantMessage.text(
            "I've completed that for you. Is there anything else I can help with?"
        )
        state.messages.append(msg)
        return msg, state

    def _handle_halt(
        self,
        state: SoteriaAgentState,
        halt: Halt | None,
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Sub-goal plan reached halting state or postcondition violation."""
        logger.info(f"[SoteriaAgent] Sub-goal {state.subgoal_count} halted")

        # Accumulate trace
        trace = halt.trace if halt is not None else (
            state.pgas_config.trace if state.pgas_config else []
        )
        state.accumulated_trace.extend(trace)

        # Clean up PGAS state
        state.mode = "conversation"
        state.pgas = None
        state.pgas_config = None
        state.executor_agent = None
        state.plan = None

        msg = AssistantMessage.text(
            "I'm sorry, but I'm unable to complete that request based on our "
            "current policies. Is there anything else I can help you with?"
        )
        state.messages.append(msg)
        return msg, state

    def _abort_execution(
        self,
        state: SoteriaAgentState,
        reason: str,
    ) -> tuple[AssistantMessage, SoteriaAgentState]:
        """Abort PGAS execution due to an unexpected error."""
        logger.error(f"[SoteriaAgent] Aborting execution: {reason}")

        if state.pgas_config is not None:
            state.accumulated_trace.extend(state.pgas_config.trace)

        state.mode = "conversation"
        state.pgas = None
        state.pgas_config = None
        state.executor_agent = None
        state.plan = None

        msg = AssistantMessage.text(
            "I apologize for the inconvenience. Let me transfer you to a human "
            "agent who can assist you further."
        )
        state.messages.append(msg)
        return msg, state

    # ------------------------------------------------------------------
    # Sub-goal extraction
    # ------------------------------------------------------------------

    def _extract_subgoal(self, state: SoteriaAgentState) -> str | None:
        """Extract the current actionable sub-goal from conversation history.

        Uses the LLM (via DSPy) to identify what the user is asking for based
        on the full conversation context.
        """
        import dspy

        # Build conversation summary for sub-goal extraction
        conv_parts = []
        for msg in state.messages:
            if isinstance(msg, UserMessage):
                conv_parts.append(f"User: {msg.content}")
            elif isinstance(msg, AssistantMessage) and msg.content:
                conv_parts.append(f"Agent: {msg.content}")
        conversation = "\n".join(conv_parts[-10:])  # last 10 messages

        if not conversation.strip():
            return None

        # Use DSPy for sub-goal extraction
        extract = dspy.Predict(
            dspy.Signature(
                "conversation: str, policy: str -> subgoal: str, is_actionable: bool",
            ).with_instructions(
                "Given the conversation between user and agent, identify the user's "
                "current actionable sub-goal. An actionable sub-goal is a specific "
                "request that requires tool calls (e.g., cancel reservation, modify "
                "flight, check status). If the user is just chatting, asking a "
                "question that doesn't need tools, or has no clear request, set "
                "is_actionable to False. Include any relevant details like user IDs, "
                "reservation IDs, etc. in the sub-goal description."
            ),
        )

        try:
            result = extract(
                conversation=conversation,
                policy=self.policy_desc[:2000],  # truncate policy to save tokens
            )
            is_actionable = str(result.is_actionable).lower() in ("true", "yes", "1")
            if is_actionable and result.subgoal.strip():
                return result.subgoal.strip()
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Sub-goal extraction failed: {e}")

        return None

    def _generate_text_reply(
        self, state: SoteriaAgentState
    ) -> AssistantMessage:
        """Generate a text reply when no actionable sub-goal is found."""
        import dspy

        conv_parts = []
        for msg in state.messages:
            if isinstance(msg, UserMessage):
                conv_parts.append(f"User: {msg.content}")
            elif isinstance(msg, AssistantMessage) and msg.content:
                conv_parts.append(f"Agent: {msg.content}")
        conversation = "\n".join(conv_parts[-10:])

        reply_gen = dspy.Predict(
            dspy.Signature(
                "conversation: str, policy: str -> reply: str",
            ).with_instructions(
                "You are a customer service agent. Generate a helpful reply to the "
                "user based on the conversation. If the user's request is unclear, "
                "ask for clarification. If there's nothing more to do, politely "
                "wrap up the conversation. Include ###STOP### at the end of your "
                "reply ONLY if the conversation is clearly finished."
            ),
        )

        try:
            result = reply_gen(
                conversation=conversation,
                policy=self.policy_desc[:2000],
            )
            content = result.reply.strip()
        except Exception as e:
            logger.warning(f"[SoteriaAgent] Text reply generation failed: {e}")
            content = "How can I help you today?"

        msg = AssistantMessage.text(content)
        state.messages.append(msg)
        return msg

    # ------------------------------------------------------------------
    # Public accessors
    # ------------------------------------------------------------------

    def get_accumulated_trace(self, state: SoteriaAgentState) -> list[TraceEvent]:
        """Return the accumulated trace across all sub-goals."""
        return list(state.accumulated_trace)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Ensure args are JSON-serializable for tau2-bench ToolCall."""
    result = {}
    for k, v in args.items():
        if isinstance(v, (str, int, float, bool, type(None))):
            result[k] = v
        elif isinstance(v, (list, tuple)):
            result[k] = [_serialize_val(x) for x in v]
        elif isinstance(v, dict):
            result[k] = {str(kk): _serialize_val(vv) for kk, vv in v.items()}
        else:
            # Pydantic models, dataclasses, etc.
            if hasattr(v, 'model_dump'):
                result[k] = v.model_dump()
            elif hasattr(v, '__dict__'):
                result[k] = {kk: _serialize_val(vv) for kk, vv in v.__dict__.items()}
            else:
                result[k] = str(v)
    return result


def _serialize_val(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_serialize_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _serialize_val(vv) for k, vv in v.items()}
    if hasattr(v, 'model_dump'):
        return v.model_dump()
    return str(v)


# ---------------------------------------------------------------------------
# Factory for tau2-bench registry
# ---------------------------------------------------------------------------

def make_soteria_agent_factory(
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry,
    specs: list[Spec] | None = None,
    policy_desc: str | None = None,
    planner_lm: Any | None = None,
    executor_lm: Any | None = None,
    decomposer_lm: Any | None = None,
    use_decomposer: bool = False,
    plan_retries: int = 5,
    unrolling_bound: int = 2,
) -> Callable:
    """Create a factory function for SoteriaAgent that captures Soteria-specific
    components in a closure.

    The returned factory has the signature expected by tau2-bench's
    ``registry.register_agent_factory()``:
        ``factory(tools, domain_policy, **kwargs) -> HalfDuplexAgent``
    """

    def factory(tools: list[Tool], domain_policy: str, **kwargs) -> SoteriaAgent:
        return SoteriaAgent(
            tools=tools,
            domain_policy=domain_policy,
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            specs=specs,
            policy_desc=policy_desc or domain_policy,
            planner_lm=planner_lm,
            executor_lm=executor_lm,
            decomposer_lm=decomposer_lm,
            use_decomposer=use_decomposer,
            plan_retries=plan_retries,
            unrolling_bound=unrolling_bound,
        )

    return factory
