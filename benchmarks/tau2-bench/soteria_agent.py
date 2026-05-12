"""Tau2-bench adapter for SoteriaAgent.

Thin wrapper that implements tau2-bench's ``HalfDuplexAgent`` interface by
translating between tau2 message types and the generic
:class:`~soteria.api.conversational.AgentResponse`.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Optional

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool

from soteria.api.conversational import (
    AgentResponse,
    AgentResponseKind,
    SoteriaAgent,
    SoteriaAgentState,
    positional_to_named,
)
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.verify.language.core import Spec


# ---------------------------------------------------------------------------
# Tau2 agent state (extends generic state with tau2 message history)
# ---------------------------------------------------------------------------

class Tau2SoteriaAgentState:
    """Wraps :class:`SoteriaAgentState` with tau2-specific message tracking."""

    def __init__(self, inner: SoteriaAgentState) -> None:
        self.inner = inner
        self.tau2_messages: list[Message] = []


# ---------------------------------------------------------------------------
# Message translation helpers (defined before the class that uses them)
# ---------------------------------------------------------------------------

STOP_TOKEN = "###STOP###"
_STOP_SIGNALS = {"###STOP###", "###TRANSFER###", "###OUT_OF_SCOPE###"}


def _is_stop_signal(message: UserMessage) -> bool:
    """Check whether a user message contains a tau2 stop signal."""
    content = message.content or ""
    return any(sig in content for sig in _STOP_SIGNALS)


def _extract_user_text(message: ValidAgentInputMessage) -> str | None:
    """Extract plain text from a tau2 user message."""
    if isinstance(message, UserMessage):
        return message.content
    return None


def _extract_tool_result(
    message: ValidAgentInputMessage,
) -> tuple[Any, bool]:
    """Extract (result_value, is_error) from a tau2 tool message."""
    if isinstance(message, MultiToolMessage):
        tool_msg = message.tool_messages[0]
    elif isinstance(message, ToolMessage):
        tool_msg = message
    else:
        return str(message), True

    content = tool_msg.content
    try:
        result = json.loads(content) if isinstance(content, str) else content
    except (json.JSONDecodeError, TypeError):
        result = content
    return result, tool_msg.error


def _response_to_assistant_message(resp: AgentResponse) -> AssistantMessage:
    """Convert a generic :class:`AgentResponse` to a tau2 AssistantMessage."""
    if resp.kind == AgentResponseKind.TOOL_CALL:
        tool_call = ToolCall(
            id=resp.tool_call_id or str(uuid.uuid4())[:8],
            name=resp.tool_name,
            arguments=resp.tool_args or {},
            requestor="assistant",
        )
        return AssistantMessage(
            role="assistant",
            content=None,
            tool_calls=[tool_call],
        )
    elif resp.kind == AgentResponseKind.ESCALATE:
        return AssistantMessage.text(STOP_TOKEN)
    else:
        return AssistantMessage.text(resp.text or "")


# ---------------------------------------------------------------------------
# Tau2 adapter
# ---------------------------------------------------------------------------


class Tau2SoteriaAgent(HalfDuplexAgent[Tau2SoteriaAgentState]):
    """Tau2-bench ``HalfDuplexAgent`` backed by :class:`SoteriaAgent`."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        agent: SoteriaAgent,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self._agent = agent

        # Build a tool-name → tau2 Tool map so sub-plan execution can
        # call external tools through the same Environment callables
        # (keeping DB state synchronized).
        tool_map = {t.name: t for t in tools}

        def _env_eval(
            action: str, args: tuple,
        ) -> tuple[Any, None] | tuple[None, str]:
            t = tool_map.get(action)
            if t is None:
                return None, f"Tool '{action}' not found in environment"
            named = positional_to_named(action, args, agent.tool_registry)
            try:
                result = t(**named)
                coerced = agent._coerce_tool_result(action, result)
                return coerced, None
            except Exception as exc:
                return None, str(exc)

        agent._env_eval = _env_eval

    # -- HalfDuplexAgent interface -----------------------------------------

    def get_init_state(
        self, message_history: Optional[list[Message]] = None
    ) -> Tau2SoteriaAgentState:
        inner = self._agent.init_state()
        state = Tau2SoteriaAgentState(inner)
        if message_history:
            state.tau2_messages = list(message_history)
        return state

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: Tau2SoteriaAgentState,
    ) -> tuple[AssistantMessage, Tau2SoteriaAgentState]:
        inner = state.inner

        # Check for user-simulator stop signals before processing.
        # These indicate the conversation is over — do not attempt
        # sub-goal extraction or planning on stop signals.
        if isinstance(message, UserMessage) and _is_stop_signal(message):
            self._agent._clear_pgas(inner)
            resp = AgentResponse(
                kind=AgentResponseKind.TEXT,
                text=STOP_TOKEN,
            )
        elif inner.mode == "executing":
            if isinstance(message, (ToolMessage, MultiToolMessage)):
                # Feed tool result back into PGAS
                result_val, is_error = _extract_tool_result(message)
                resp, inner = self._agent.handle_tool_result(
                    result=result_val, error=is_error, state=inner,
                )
            else:
                # User message during execution — the agent yielded to
                # ask the user a question.  Feed the reply as context
                # and resume execution.
                user_text = _extract_user_text(message) or ""
                inner.messages.append({"role": "user", "content": user_text})
                if inner.pvsg_spec_guard is not None:
                    inner.pvsg_pending_feedback = f"[USER REPLY] {user_text}"
                    # Persist the assistant→user exchange in execution_context
                    # so it survives across sessions (trace is cleared per session).
                    last_assistant = ""
                    for m in reversed(inner.messages):
                        if m.get("role") == "assistant":
                            last_assistant = m.get("content", "")
                            break
                    from soteria.api.conversational import ContextEntry
                    n = sum(1 for k in inner.execution_context if k.startswith("user_exchange"))
                    inner.execution_context[f"user_exchange_{n + 1}"] = ContextEntry(
                        value={"agent_asked": last_assistant, "user_replied": user_text},
                        tag="user_reply",
                        subgoal_index=inner.subgoal_count,
                    )
                    resp, inner = self._agent._step_until_yield_pvsg(inner)
                else:
                    resp = AgentResponse(
                        kind=AgentResponseKind.TEXT,
                        text="I understand. Let me continue working on your request.",
                    )
        else:
            # Extract user text and forward to agent
            user_text = _extract_user_text(message)
            if user_text is None:
                # Non-text message in conversation mode — ignore gracefully
                resp = AgentResponse(
                    kind=AgentResponseKind.TEXT,
                    text="How can I help you?",
                )
            else:
                resp, inner = self._agent.handle_user_message(
                    text=user_text, state=inner,
                )

        state.inner = inner
        msg = _response_to_assistant_message(resp)
        state.tau2_messages.append(msg)
        return msg, state

    @classmethod
    def is_stop(cls, message: AssistantMessage) -> bool:
        if message.content is None:
            return False
        return STOP_TOKEN in message.content

    # -- Accessors for post-simulation evaluation --------------------------

    def get_accumulated_trace(self, state: Tau2SoteriaAgentState):
        """Return Soteria trace across all sub-goals."""
        return self._agent.get_accumulated_trace(state.inner)

    @property
    def agent(self) -> SoteriaAgent:
        return self._agent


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
    enable_replan: bool = False,
    max_replans: int = 1,
    terminal_actions: set[str] | None = None,
    verification_backend: str | None = None,
    debug_snapshots: bool = False,
    execution_mode: str = "pgas",
    pvsg_spec_retries: int = 3,
    supplementary_executor_prompt: str = "",
    disable_verification: bool = False,
    disable_spec_guard: bool = False,
) -> Callable:
    """Create a factory for :class:`Tau2SoteriaAgent`.

    Captures Soteria-specific components in a closure.  The returned factory
    has the signature expected by ``registry.register_agent_factory()``.
    """

    def factory(tools: list[Tool], domain_policy: str, **kwargs) -> Tau2SoteriaAgent:
        # Tools from the tau2-bench Environment — only these are yielded
        # to the orchestrator for external execution.  All other tools
        # in the Soteria registry (helpers like check_no_flown,
        # hours_difference) are executed locally.
        external_tool_names = {t.name for t in tools}

        agent = SoteriaAgent(
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            domain_policy=domain_policy,
            specs=specs,
            policy_desc=policy_desc or domain_policy,
            planner_lm=planner_lm,
            executor_lm=executor_lm,
            decomposer_lm=decomposer_lm,
            use_decomposer=use_decomposer,
            plan_retries=plan_retries,
            external_tool_names=external_tool_names,
            unrolling_bound=unrolling_bound,
            enable_replan=enable_replan,
            max_replans=max_replans,
            terminal_actions=terminal_actions,
            verification_backend=verification_backend,
            debug_snapshots=debug_snapshots,
            execution_mode=execution_mode,
            pvsg_spec_retries=pvsg_spec_retries,
            supplementary_executor_prompt=supplementary_executor_prompt,
            disable_verification=disable_verification,
            disable_spec_guard=disable_spec_guard,
        )
        return Tau2SoteriaAgent(
            tools=tools,
            domain_policy=domain_policy,
            agent=agent,
        )

    return factory
