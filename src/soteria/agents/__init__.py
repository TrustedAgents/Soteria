"""Soteria Agents — LiteLLM-based agent framework.

Replaces the DSPy-based ``soteria.api`` layer with a clean,
manually-managed architecture built on LiteLLM.

Architecture: User/Env <-> Orchestrator <-> Planner/Executor
with guardrails (PGAS, PVSG, LLM-judge) as Orchestrator extensions.
"""

from soteria.agents.base import AgentState, LLMAgent
from soteria.agents.executor import Executor, ExecutorState, ExecutorStep, PGAS_EXECUTOR_PROMPT
from soteria.agents.guardrails import (
    Guardrail,
    LLMJudgeGuardrail,
    PGASGuardrail,
    PGASGuardrailState,
    PVSGGuardrail,
    PVSGGuardrailState,
)
from soteria.agents.llm import LLMConfig, LLMUsage, generate, make_llm_eval_tool_fn
from soteria.agents.messages import (
    AssistantMessage,
    Message,
    MessageAdapter,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from soteria.agents.orchestrator import (
    AgentResponse,
    ContextEntry,
    Orchestrator,
    OrchestratorState,
)
from soteria.agents.planner import Planner, PlannerResult, PlannerState

__all__ = [
    # Base
    "AgentState",
    "LLMAgent",
    # LLM
    "LLMConfig",
    "LLMUsage",
    "generate",
    "make_llm_eval_tool_fn",
    # Messages
    "AssistantMessage",
    "Message",
    "MessageAdapter",
    "SystemMessage",
    "ToolCall",
    "ToolMessage",
    "UserMessage",
    # Planner
    "Planner",
    "PlannerResult",
    "PlannerState",
    # Executor
    "Executor",
    "ExecutorState",
    "ExecutorStep",
    "PGAS_EXECUTOR_PROMPT",
    # Guardrails
    "Guardrail",
    "PGASGuardrail",
    "PGASGuardrailState",
    "PVSGGuardrail",
    "PVSGGuardrailState",
    "LLMJudgeGuardrail",
    # Orchestrator
    "AgentResponse",
    "ContextEntry",
    "Orchestrator",
    "OrchestratorState",
]
