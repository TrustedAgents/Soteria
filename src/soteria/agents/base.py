"""Base LLM agent class with externalized state.

Defines :class:`AgentState` and :class:`LLMAgent` — the common base for
all Soteria LLM-backed agents (Planner, Executor, Decomposer, and
user-defined agents).

Following tau2-bench's ``LLMAgentState`` / ``HalfDuplexAgent`` pattern,
agents are **stateless** — all mutable data lives in an ``AgentState``
object that is passed in and returned from each method.  The Orchestrator
owns the state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from soteria.agents.llm import LLMConfig, LLMUsage, generate
from soteria.agents.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    UserMessage,
)


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

@dataclass
class AgentState:
    """Base agent state — messages are part of the state, not the agent.

    Mirrors tau2's ``LLMAgentState``: the agent is a pure function
    ``(message, state) → (response, state)``.  The Orchestrator owns
    the state object.

    Subclasses extend with domain-specific fields (e.g., ``PlannerState``
    adds retry tracking, ``ExecutorState`` adds step count).
    """

    system_messages: list[SystemMessage] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    usage: LLMUsage = field(default_factory=LLMUsage)

    def clone(self) -> AgentState:
        """Deep-copy for checkpointing / rewind."""
        return deepcopy(self)


StateT = TypeVar("StateT", bound=AgentState)


# ---------------------------------------------------------------------------
# Base LLM agent
# ---------------------------------------------------------------------------

class LLMAgent(ABC, Generic[StateT]):
    """Base class for LLM-backed agents in Soteria.

    Agents are **stateless** — all mutable state lives in the
    :class:`AgentState` subclass, which is passed in and returned
    from each method.  This mirrors tau2's ``HalfDuplexAgent``
    pattern::

        (message, state) → (response, new_state)

    Benefits:

    - Orchestrator owns state → checkpointing, multi-instance, rewind
    - State is mutated in place for efficiency; use ``state.clone()``
      before calling if rollback is needed
    - State is inspectable → debugging, telemetry
    - Multiple Orchestrators can share one agent instance with
      different states
    """

    def __init__(self, llm_config: LLMConfig):
        self._llm_config = llm_config

    @property
    def llm_config(self) -> LLMConfig:
        return self._llm_config

    # -- Subclass contract ---------------------------------------------------

    @abstractmethod
    def get_init_state(self, **kwargs: Any) -> StateT:
        """Create initial state.  Subclasses set system messages etc."""
        ...

    @abstractmethod
    def generate_next_message(
        self,
        message: Message,
        state: StateT,
    ) -> tuple[AssistantMessage, StateT]:
        """Process an input message and return a response + updated state.

        This is the core interface — mirrors tau2's
        ``HalfDuplexAgent.generate_next_message``.
        """
        ...

    # -- Shared helpers ------------------------------------------------------

    def _call_llm(
        self,
        state: StateT,
        tools: list[dict] | None = None,
        tool_choice: str | dict | None = None,
        **kwargs: Any,
    ) -> tuple[AssistantMessage, LLMUsage]:
        """Make an LLM call using the state's message history.

        Builds messages as ``state.system_messages + state.messages``
        (same pattern as tau2's ``LLMAgent._generate_next_message``).
        Accumulates usage into ``state.usage``.
        """
        all_messages: list[Message] = list(state.system_messages) + list(state.messages)
        response, usage = generate(
            self._llm_config, all_messages, tools, tool_choice, **kwargs,
        )
        state.usage += usage
        return response, usage

    @staticmethod
    def _append_to_state(
        state: StateT,
        msg: Message,
        max_history: int | None = None,
    ) -> StateT:
        """Append a message to ``state.messages``.

        If *max_history* is set, trims to the last *N*
        user→assistant exchange pairs.  This replaces the
        ``dspy.History`` cap (planner=1, decomposer=2,
        executor=unlimited).
        """
        state.messages.append(msg)
        if max_history is not None:
            _trim_history(state.messages, max_history)
        return state


# ---------------------------------------------------------------------------
# History trimming
# ---------------------------------------------------------------------------

def _trim_history(messages: list[Message], max_exchanges: int) -> None:
    """Keep only the last *max_exchanges* user→assistant exchange pairs.

    Walks the message list from the end and counts complete
    (user, assistant) pairs.  Messages before the cutoff are removed
    in-place.
    """
    if max_exchanges <= 0:
        messages.clear()
        return

    # Count backwards to find cutoff
    pairs = 0
    cutoff = len(messages)
    i = len(messages) - 1
    while i >= 0:
        if isinstance(messages[i], AssistantMessage):
            # Look for a preceding UserMessage to form a pair
            j = i - 1
            while j >= 0 and not isinstance(messages[j], UserMessage):
                j -= 1
            if j >= 0:
                pairs += 1
                if pairs >= max_exchanges:
                    cutoff = j
                    break
                i = j - 1
            else:
                i -= 1
        else:
            i -= 1

    if cutoff > 0:
        del messages[:cutoff]
