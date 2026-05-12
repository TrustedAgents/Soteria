"""Executor agent — single-step plan-following agent via LiteLLM tool calling.

Replaces ``soteria.api.executor`` which used ``dspy.Predict``.  Uses the
:class:`LLMAgent` base class with externalized :class:`ExecutorState`.

The Executor is **mode-agnostic** — it uses native LiteLLM tool calling
to decide whether to call a tool or respond with text.  The caller
(Orchestrator / Guardrail) controls which tools are available and what
system prompt is used; the Executor does not know about PGAS vs. PVSG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from soteria.agents.base import AgentState, LLMAgent
from soteria.agents.llm import LLMConfig
from soteria.agents.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)


# ---------------------------------------------------------------------------
# Executor step output
# ---------------------------------------------------------------------------

@dataclass
class ExecutorStep:
    """Output of a single executor step."""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    text: str = ""
    tool_call_id: str | None = None


# ---------------------------------------------------------------------------
# Instructions
# ---------------------------------------------------------------------------

PGAS_EXECUTOR_PROMPT = """\
You are an executor agent following a guarded plan. On each step you MUST:

1. Make exactly ONE tool call or respond with text only (no tool call).
   Never make multiple tool calls in a single response.

2. Choose a tool ONLY from the available tools presented to you.
   If no action applies, respond with text only (no tool call).

3. Consult the plan context each step — it shows the current state, available
   transitions (with their argument patterns and guards), and all variable
   names with their current values.  Match your tool call to a transition
   listed there.

4. Use the actual values from the plan variables, not variable names as strings.
"""

# ---------------------------------------------------------------------------
# Executor state
# ---------------------------------------------------------------------------

@dataclass
class ExecutorState(AgentState):
    step_count: int = 0


# ---------------------------------------------------------------------------
# Executor agent
# ---------------------------------------------------------------------------

class Executor(LLMAgent[ExecutorState]):
    """Plan execution agent using native LiteLLM tool calling.

    Mode-agnostic: decides the next action at each step (tool call or
    text response).  The caller controls behavior via the system prompt
    and available tools — the Executor does not know about PGAS vs. PVSG.
    """

    def __init__(self, llm_config: LLMConfig):
        super().__init__(llm_config=llm_config)

    def get_init_state(self, system_prompt: str) -> ExecutorState:  # type: ignore[override]
        """Create initial state with the given system prompt.

        The caller (Orchestrator / Guardrail) is responsible for choosing
        the appropriate prompt for the execution mode.
        """
        return ExecutorState(
            system_messages=[SystemMessage(content=system_prompt)],
        )

    def generate_next_message(
        self, message: Message, state: ExecutorState,
    ) -> tuple[AssistantMessage, ExecutorState]:
        self._append_to_state(state, message)
        response, _ = self._call_llm(state)
        self._append_to_state(state, response)
        return response, state

    def step(
        self,
        state: ExecutorState,
        available_tools: list[dict],
        plan_context: str = "",
        system_msg: str = "",
    ) -> tuple[ExecutorStep, ExecutorState]:
        """Execute one step via LiteLLM tool calling.

        Parameters
        ----------
        state : ExecutorState
            Current conversation state (owned by Orchestrator).
        available_tools : list[dict]
            OpenAI function-calling schemas (from ``ToolRegistry.get_openai_schemas``).
        plan_context : str
            Current plan state: state label, variables, enabled transitions.
        system_msg : str
            Error feedback from the previous step (guard failure, etc.).
        """
        # Drop stale plan-context messages from prior steps (recomputed each step)
        state.messages = [
            m for m in state.messages
            if not (isinstance(m, UserMessage) and m.content.startswith("Plan context:\n"))
        ]
        if plan_context:
            self._append_to_state(state, UserMessage(content=f"Plan context:\n{plan_context}"))
        if system_msg:
            self._append_to_state(state, UserMessage(content=f"System feedback:\n{system_msg}"))

        response, _ = self._call_llm(
            state,
            tools=available_tools,
            tool_choice="auto",
            parallel_tool_calls=False,
        )
        self._append_to_state(state, response)
        state.step_count += 1

        if response.is_tool_call():
            tc = response.tool_calls[0]  # type: ignore[index]
            step = ExecutorStep(
                tool_name=tc.name,
                tool_args=tc.arguments,
                text=response.content or "",
                tool_call_id=tc.id,
            )
        else:
            step = ExecutorStep(text=response.content or "")

        return step, state

    @staticmethod
    def feed_tool_result(
        state: ExecutorState,
        tool_call_id: str,
        result: str,
        error: bool = False,
    ) -> ExecutorState:
        """Feed tool execution result back into state's message history."""
        state.messages.append(ToolMessage(
            tool_call_id=tool_call_id,
            content=result,
            error=error,
        ))
        return state
