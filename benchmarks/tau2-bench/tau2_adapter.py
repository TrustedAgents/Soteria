"""Tau2-bench adapter for the new Soteria agents framework.

Provides :class:`Tau2MessageAdapter` (converts between Soteria and tau2
message types) and :class:`Tau2SoteriaAgent` (a tau2 ``HalfDuplexAgent``
backed by :class:`~soteria.agents.orchestrator.Orchestrator`).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Callable, Optional

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage as Tau2AssistantMessage,
    Message as Tau2Message,
    MultiToolMessage,
    ToolCall as Tau2ToolCall,
    ToolMessage as Tau2ToolMessage,
    UserMessage as Tau2UserMessage,
)
from tau2.environment.tool import Tool

from soteria.agents.llm import LLMConfig
from soteria.agents.messages import (
    AssistantMessage,
    Message,
    MessageAdapter,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from soteria.agents.orchestrator import AgentResponse, Orchestrator, OrchestratorState
from soteria.agents.planner import Planner
from soteria.agents.executor import Executor
from soteria.agents.guardrails import Guardrail, PGASGuardrail, PVSGGuardrail
from soteria.utils.compile import PlanRegistry, ToolRegistry
from soteria.verify.language.core import Spec


# ---------------------------------------------------------------------------
# Message adapter
# ---------------------------------------------------------------------------

class Tau2MessageAdapter(MessageAdapter):
    """Converts between Soteria messages and tau2-bench message types."""

    def to_external(self, msg: Message) -> Tau2Message:
        if isinstance(msg, AssistantMessage):
            if msg.is_tool_call():
                tool_calls = [
                    Tau2ToolCall(
                        id=tc.id,
                        name=tc.name,
                        arguments=tc.arguments,
                        requestor="assistant",
                    )
                    for tc in (msg.tool_calls or [])
                ]
                return Tau2AssistantMessage(
                    role="assistant", content=None, tool_calls=tool_calls,
                )
            return Tau2AssistantMessage(role="assistant", content=msg.content or "")

        if isinstance(msg, UserMessage):
            return Tau2UserMessage(role="user", content=msg.content)

        if isinstance(msg, ToolMessage):
            return Tau2ToolMessage(
                id=msg.tool_call_id, role="tool", content=msg.content,
                requestor="assistant", error=msg.error,
            )

        raise TypeError(f"Cannot convert {type(msg)} to tau2 message")

    def from_external(self, msg: Tau2Message) -> Message:
        if isinstance(msg, Tau2UserMessage):
            return UserMessage(content=msg.content or "")

        if isinstance(msg, Tau2ToolMessage):
            return ToolMessage(
                tool_call_id=msg.id, content=msg.content or "",
                error=msg.error,
            )

        if isinstance(msg, MultiToolMessage):
            first = msg.tool_messages[0]
            return ToolMessage(
                tool_call_id=first.id, content=first.content or "",
                error=first.error,
            )

        if isinstance(msg, Tau2AssistantMessage):
            tool_calls = None
            if msg.is_tool_call():
                tool_calls = [
                    ToolCall(id=tc.id, name=tc.name, arguments=tc.arguments)
                    for tc in (msg.tool_calls or [])
                ]
            return AssistantMessage(content=msg.content, tool_calls=tool_calls)

        raise TypeError(f"Cannot convert {type(msg)} to Soteria message")

    def extract_text(self, msg: Tau2Message) -> str:
        if isinstance(msg, Tau2UserMessage):
            return msg.content or ""
        if isinstance(msg, Tau2AssistantMessage):
            return msg.content or ""
        return ""

    def extract_tool_result(self, msg: Tau2Message) -> tuple[str, str, bool]:
        if isinstance(msg, MultiToolMessage):
            m = msg.tool_messages[0]
        elif isinstance(msg, Tau2ToolMessage):
            m = msg
        else:
            return ("", str(msg), True)
        return (m.id, m.content or "", m.error)


# ---------------------------------------------------------------------------
# Stop signals
# ---------------------------------------------------------------------------

STOP_TOKEN = "###STOP###"
_STOP_SIGNALS = {"###STOP###", "###TRANSFER###", "###OUT_OF_SCOPE###"}


def _is_stop_signal(message: Tau2UserMessage) -> bool:
    content = message.content or ""
    return any(sig in content for sig in _STOP_SIGNALS)


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class Tau2SoteriaAgentState:
    """Wraps :class:`OrchestratorState` with tau2-specific tracking."""

    def __init__(self, inner: OrchestratorState) -> None:
        self.inner = inner
        self.tau2_messages: list[Tau2Message] = []


# ---------------------------------------------------------------------------
# Tau2 agent
# ---------------------------------------------------------------------------

class Tau2SoteriaAgent(HalfDuplexAgent[Tau2SoteriaAgentState]):
    """Tau2-bench ``HalfDuplexAgent`` backed by Soteria's :class:`Orchestrator`.

    The Orchestrator runs tools internally via ``ToolRegistry``.  To keep
    tau2's database state synchronized, the factory replaces ToolRegistry
    callables with wrappers that call tau2 ``Environment`` tools.
    """

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        orchestrator: Orchestrator,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self._orchestrator = orchestrator

    def get_init_state(
        self, message_history: Optional[list[Tau2Message]] = None,
    ) -> Tau2SoteriaAgentState:
        inner = self._orchestrator.init_state()
        state = Tau2SoteriaAgentState(inner)
        if message_history:
            state.tau2_messages = list(message_history)
        return state

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: Tau2SoteriaAgentState,
    ) -> tuple[Tau2AssistantMessage, Tau2SoteriaAgentState]:
        inner = state.inner

        if isinstance(message, Tau2UserMessage) and _is_stop_signal(message):
            msg = Tau2AssistantMessage.text(STOP_TOKEN)
            state.tau2_messages.append(msg)
            return msg, state

        if isinstance(message, Tau2UserMessage):
            resp, inner = self._orchestrator.handle_user_message(
                message.content or "", inner,
            )
        elif isinstance(message, (Tau2ToolMessage, MultiToolMessage)):
            # Shouldn't happen — Orchestrator runs tools internally.
            # But handle gracefully for mid-conversation resumption.
            resp, inner = self._orchestrator.handle_user_message(
                str(message.content if hasattr(message, 'content') else message),
                inner,
            )
        else:
            resp = AgentResponse(text="How can I help you?")

        state.inner = inner
        msg = _response_to_tau2_message(resp)
        state.tau2_messages.append(msg)
        return msg, state

    @classmethod
    def is_stop(cls, message: Tau2AssistantMessage) -> bool:
        if message.content is None:
            return False
        return STOP_TOKEN in message.content

    def get_accumulated_trace(self, state: Tau2SoteriaAgentState):
        return state.inner.accumulated_trace

    @property
    def orchestrator(self) -> Orchestrator:
        return self._orchestrator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _response_to_tau2_message(resp: AgentResponse) -> Tau2AssistantMessage:
    return Tau2AssistantMessage.text(resp.text or "")


def _bind_tau2_tools_to_registry(
    tau2_tools: list[Tool],
    tool_registry: ToolRegistry,
) -> None:
    """Replace ToolRegistry callables with tau2 Environment tool wrappers.

    This ensures the Orchestrator's internal tool execution goes through
    tau2's Environment, keeping database state synchronized.
    """
    tau2_map = {t.name: t for t in tau2_tools}
    for name, tau2_tool in tau2_map.items():
        if name in tool_registry.tools:
            original = tool_registry.tools[name]
            def _make_wrapper(t=tau2_tool, orig=original):
                def wrapper(*args, **kwargs):
                    return t(*args, **kwargs)
                wrapper.__name__ = t.name
                wrapper.__doc__ = orig.__doc__
                wrapper.__wrapped__ = orig
                return wrapper
            tool_registry.tools[name] = _make_wrapper()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_soteria_agent_factory(
    tool_registry: ToolRegistry,
    plan_registry: PlanRegistry,
    specs: list[Spec] | None = None,
    policy_desc: str | None = None,
    planner_model: str | None = None,
    executor_model: str | None = None,
    plan_retries: int = 5,
    execution_mode: str = "pvsg",
    pvsg_spec_retries: int = 3,
    max_steps: int = 50,
    allow_user_interaction: bool = True,
) -> Callable:
    """Create a factory for :class:`Tau2SoteriaAgent`.

    The returned factory has the signature expected by tau2-bench's
    ``registry.register_agent_factory()``.
    """

    def factory(tools: list[Tool], domain_policy: str, **kwargs) -> Tau2SoteriaAgent:
        _bind_tau2_tools_to_registry(tools, tool_registry)

        planner_config = LLMConfig.from_settings(model=planner_model)
        executor_config = LLMConfig.from_settings(model=executor_model)

        planner = Planner(
            llm_config=planner_config,
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            policy_desc=policy_desc or domain_policy,
        )
        executor = Executor(llm_config=executor_config)

        if execution_mode == "pgas":
            guardrail = PGASGuardrail(
                tool_registry=tool_registry,
                plan_registry=plan_registry,
            )
        else:
            guardrail = PVSGGuardrail(
                tool_registry=tool_registry,
                specs=specs or [],
                domain_policy=domain_policy,
                spec_retries=pvsg_spec_retries,
            )

        orchestrator = Orchestrator(
            planner=planner,
            executor=executor,
            tool_registry=tool_registry,
            plan_registry=plan_registry,
            domain_policy=domain_policy,
            specs=specs,
            guardrail=guardrail,
            message_adapter=Tau2MessageAdapter(),
            planner_retries=plan_retries,
            max_steps=max_steps,
            allow_user_interaction=allow_user_interaction,
        )

        return Tau2SoteriaAgent(
            tools=tools,
            domain_policy=domain_policy,
            orchestrator=orchestrator,
        )

    return factory
