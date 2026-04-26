"""Executor module — single-step plan-following agent via DSPy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import dspy
from loguru import logger

from soteria.plan.transition import Val, Var


# ---------------------------------------------------------------------------
# Structured output of the DSPy plan agent
# ---------------------------------------------------------------------------

@dataclass
class ToolCallPrediction:
    """
    Output of Executor.forward().

    tool_name  : action name requested by the LLM, or None for a text-only step
    tool_args  : positional argument tuple for the tool, or None
    text       : the LLM's prose / reasoning (always present)
    """
    tool_name: str | None
    tool_args: tuple[Val, ...] | None
    text: str


# ---------------------------------------------------------------------------
# DSPy Signature
# ---------------------------------------------------------------------------

_EXECUTOR_INSTRUCTIONS = """\
You are an executor agent following a guarded plan. On each step you MUST:

1. Choose tool_name ONLY from the available_actions list.  Never invent or use
   an action not listed there.  If no action applies, set tool_name to '__none__'.

2. For tool_args_json, pass a JSON array of positional arguments using these rules:
   - Plan variable reference: use the variable name as a plain JSON string.
     Example: "balance", "user_id"
   - String literal (a constant, not a variable): wrap in extra single quotes.
     Example: "'USD'", "'active'"
   - Numeric or boolean literal: use the JSON number/boolean directly.
     Example: 10, true
   - Expression: put the whole expression in one string.
     Example: "amount * 0.9"
   - $__result__ is reserved for the previous tool's return value.

3. Consult plan_context each step — it shows the current state, available
   transitions (with their argument patterns and guards), and all variable
   names with their current values.  Match your tool call to a transition
   listed there.
"""


class _PlanStepSignature(dspy.Signature):
    """
    One step of an agent following a guarded plan.

    Output either a tool call (by filling tool_name and tool_args_json) or a
    plain text response (by setting tool_name to the sentinel '__none__').
    """

    plan_context: str = dspy.InputField(
        desc=(
            "Current plan state: state label, available transitions "
            "(with argument patterns and guards), and all plan variables "
            "with their current values."
        )
    )
    history: dspy.History = dspy.InputField(
        desc="Full conversation / tool-result history so far."
    )
    system_msg: str = dspy.InputField(
        desc=(
            "Feedback from the PGAS system — runtime errors, guard failures, "
            "or JSON format errors from the previous step.  Empty if all is well."
        )
    )
    available_actions: str = dspy.InputField(
        desc=(
            "Comma-separated list of permitted action names at this plan step.  "
            "You MUST choose tool_name from this list or use '__none__'."
        )
    )
    tool_name: str = dspy.OutputField(
        desc=(
            "Name of the tool to call next — MUST be one of available_actions.  "
            "Use '__none__' when producing a plain text response."
        )
    )
    tool_args_json: str = dspy.OutputField(
        desc=(
            "JSON array of positional arguments for the tool.\n"
            "- Variable reference → plain JSON string: e.g. \"balance\"\n"
            "- String literal   → extra single quotes: e.g. \"'USD'\"\n"
            "- Number / bool    → JSON literal: e.g. 10 or true\n"
            "- Expression       → one string: e.g. \"amount * 0.9\"\n"
            "Examples: [\"balance\", 10] or [\"user_id\", \"'USD'\", \"amount * 0.9\"]"
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning.  Always fill this field."
    )


# ---------------------------------------------------------------------------
# DSPy module
# ---------------------------------------------------------------------------

_MAX_JSON_RETRIES = 2


class Executor(dspy.Module):
    """
    Single-step plan agent.

    Wraps dspy.Predict(_PlanStepSignature).  The LM outputs tool_name,
    tool_args_json, and a prose response; this module parses them into a
    ToolCallPrediction without executing the tool.

    Parameters
    ----------
    available_actions:
        If provided, this fixed list is passed to every forward() call.
        If None, the caller must pass available_actions= at call time.
    """

    def __init__(self, available_actions: list[str] | None = None, lm=None) -> None:
        super().__init__()
        self._predict = dspy.Predict(_PlanStepSignature, lm=lm)
        self._predict.signature = self._predict.signature.with_instructions(
            _EXECUTOR_INSTRUCTIONS
        )
        self._available_actions = available_actions
        self.trace = dspy.History(messages=[])

    def forward(
        self,
        available_actions: list[str] | None = None,
        system_msg: str = "",
        plan_context: str = "",
    ) -> ToolCallPrediction:
        actions = available_actions or self._available_actions or []
        actions_str = ", ".join(actions)

        # Retry loop: on JSON parse failure feed the error back as system_msg
        # so the LLM can correct its output format without losing plan context.
        active_system_msg = system_msg
        last_pred = None
        for attempt in range(_MAX_JSON_RETRIES + 1):
            pred = self._predict(
                plan_context=plan_context,
                history=self.trace,
                system_msg=active_system_msg,
                available_actions=actions_str,
            )
            last_pred = pred

            # Handle None or empty tool_name (model didn't return expected fields)
            if pred.tool_name is None:
                logger.warning("[Executor] Model returned None for tool_name, treating as text-only")
                self.trace.messages.append({
                    "plan_context": plan_context,
                    "available_actions": actions_str,
                    **pred,
                })
                return ToolCallPrediction(tool_name=None, tool_args=None, text=pred.response or "")

            raw_name = pred.tool_name.strip()

            if raw_name == "__none__":
                self.trace.messages.append({
                    "plan_context": plan_context,
                    "available_actions": actions_str,
                    **pred,
                })
                return ToolCallPrediction(tool_name=None, tool_args=None, text=pred.response)

            # Parse positional args from JSON array
            try:
                args_list: list[Any] = json.loads(pred.tool_args_json)
                if not isinstance(args_list, list):
                    raise ValueError("Expected a JSON array (e.g. [\"arg1\", 10])")
                tool_args = tuple(args_list)
                # Success — record in trace and return
                self.trace.messages.append({
                    "plan_context": plan_context,
                    "available_actions": actions_str,
                    **pred,
                })
                return ToolCallPrediction(
                    tool_name=raw_name, tool_args=tool_args, text=pred.response
                )
            except (json.JSONDecodeError, ValueError) as exc:
                if attempt < _MAX_JSON_RETRIES:
                    active_system_msg = (
                        f"Your tool_args_json was not valid JSON: {exc}. "
                        f"Fix the format — it must be a JSON array like "
                        f"[\"variable_name\", 10] or [\"'string literal'\"]."
                    )
                    continue
                # All retries exhausted — fall back to text-only step so the
                # guardrail can report the issue rather than crashing.
                self.trace.messages.append({
                    "plan_context": plan_context,
                    "available_actions": actions_str,
                    **pred,
                })
                return ToolCallPrediction(
                    tool_name=None, tool_args=None, text=pred.response
                )

        # Unreachable, but satisfies the type checker
        return ToolCallPrediction(tool_name=None, tool_args=None, text="")


# ---------------------------------------------------------------------------
# PVSG executor — plan-as-guidance, not strict FSM
# ---------------------------------------------------------------------------

def build_pvsg_static_instructions(
    task_objective: str,
    available_tools: str,
    domain_policy: str = "",
    unverified_specs: str = "",
) -> str:
    """Build the STABLE part of the system prompt (set once per plan)."""
    parts = [
        "You are executing a task guided by a plan.",
        "",
        f"OBJECTIVE: {task_objective}",
        "",
        "RULES:",
        "- You may call any available tool, not just those in the plan.",
        "- Use argument values from the execution context as indicated by the plan's argument bindings.",
        "- Follow the plan's ordering when possible.",
        "- A spec guard enforces POLICY RULES automatically. If it blocks an action:",
        '  * "no call to X found" → you must call X first (ordering requirement)',
        '  * "constraint failed" → a required condition is not met (check the policy)',
        "  Do NOT retry the blocked action. Read the violation, take the prerequisite",
        "  step, or transfer to a human agent.",
        "- When the task is complete, set tool_name to '__done__'.",
        "",
        "For tool_args_json, pass a JSON object with NAMED arguments using ACTUAL VALUES",
        "from the execution context — NOT variable names from the plan.",
        "The plan shows bindings like flights=reservation.flights — this means extract",
        "the flights field from the reservation result in the execution context and pass",
        "the actual data.",
        'Example: {"user_id": "usr_123", "flights": [{"flight_number": "HAT1", ...}]}',
    ]
    if domain_policy:
        parts.extend(["", "═══ POLICY ═══", domain_policy])
    if unverified_specs:
        parts.extend([
            "",
            "═══ UNVERIFIED SAFETY REQUIREMENTS ═══",
            "The following policy rules could NOT be statically verified for this plan.",
            "You must be extra careful to satisfy them at runtime:",
            unverified_specs,
        ])
    parts.extend(["", "═══ AVAILABLE TOOLS ═══", available_tools])
    return "\n".join(parts)


class _PVSGStepSignature(dspy.Signature):
    """One step of a spec-guarded executor using the plan as guidance."""

    task: str = dspy.InputField(
        desc="The task objective and available tools."
    )
    plan_and_context: str = dspy.InputField(
        desc="Current plan worklist and execution context."
    )
    feedback: str = dspy.InputField(
        desc="Result or error from the previous step. Empty on first step."
    )
    reasoning: str = dspy.OutputField(
        desc="Step-by-step reasoning about what to do next."
    )
    tool_name: str = dspy.OutputField(
        desc="Name of the tool to call, or '__done__' if task is complete."
    )
    tool_args_json: str = dspy.OutputField(
        desc="JSON object of arguments for the tool, or '{}' if done."
    )


class PVSGExecutor(dspy.Module):
    """Executor for PVSG mode.

    Static parts (objective, tools, policy) are set once via
    ``set_static_instructions``.  Dynamic parts (plan worklist,
    execution context) are passed per step as input fields.
    """

    def __init__(self, lm=None) -> None:
        super().__init__()
        self._predict = dspy.Predict(_PVSGStepSignature)
        if lm is not None:
            self._predict.lm = lm
        self.trace: list[dict] = []
        self._task_instructions = ""

    def set_static_instructions(
        self,
        task_objective: str,
        available_tools: str,
        domain_policy: str = "",
        unverified_specs: str = "",
    ) -> None:
        instructions = build_pvsg_static_instructions(
            task_objective, available_tools, domain_policy,
            unverified_specs,
        )
        self._predict.signature = self._predict.signature.with_instructions(
            instructions
        )
        self._task_instructions = instructions

    def forward(
        self,
        plan_and_context: str = "",
        system_msg: str = "",
        **_kwargs,
    ) -> ToolCallPrediction:
        active_feedback = system_msg
        none_retries = 0
        max_none_retries = 2  # Retry up to 2 times if tool_name is None

        for attempt in range(_MAX_JSON_RETRIES + 1):
            pred = self._predict(
                task=self._task_instructions,
                plan_and_context=plan_and_context,
                feedback=active_feedback,
            )

            # Handle None or empty tool_name (model didn't return expected fields)
            if pred.tool_name is None:
                none_retries += 1
                if none_retries <= max_none_retries:
                    logger.warning(f"[PVSGExecutor] Model returned None for tool_name (retry {none_retries}/{max_none_retries})")
                    active_feedback = (
                        "You must provide a tool_name. Either:\n"
                        "1. Name a tool from the available tools list\n"
                        "2. Use '__done__' if the task is complete\n"
                        "Please try again with a valid tool_name."
                    )
                    continue
                # After retries exhausted, treat as done
                logger.warning("[PVSGExecutor] Model returned None for tool_name after retries, treating as done")
                self.trace.append({"pred": str(pred)})
                return ToolCallPrediction(
                    tool_name="__done__",
                    tool_args=None,
                    text=getattr(pred, "reasoning", "") or "",
                )

            raw_name = pred.tool_name.strip()

            if raw_name in ("__none__", "__done__"):
                self.trace.append({"tool_name": raw_name, "reasoning": getattr(pred, "reasoning", "")})
                return ToolCallPrediction(
                    tool_name=raw_name if raw_name == "__done__" else None,
                    tool_args=None,
                    text=getattr(pred, "reasoning", ""),
                )

            try:
                args_dict: dict[str, Any] = json.loads(pred.tool_args_json)
                if not isinstance(args_dict, dict):
                    raise ValueError("Expected a JSON object (e.g. {\"key\": \"value\"})")
                self.trace.append({"tool_name": raw_name, "args": args_dict, "reasoning": getattr(pred, "reasoning", "")})
                return ToolCallPrediction(
                    tool_name=raw_name,
                    tool_args=tuple(args_dict.values()),
                    text=getattr(pred, "reasoning", ""),
                )
            except (json.JSONDecodeError, ValueError) as exc:
                if attempt < _MAX_JSON_RETRIES:
                    active_feedback = (
                        f"Your tool_args_json was not valid JSON: {exc}. "
                        f"Fix the format — it must be a JSON object like "
                        f'{{\"param_name\": \"value\"}}.'
                    )
                    continue
                self.trace.append({"error": str(exc)})
                return ToolCallPrediction(
                    tool_name=None, tool_args=None, text=getattr(pred, "reasoning", "")
                )

        return ToolCallPrediction(tool_name=None, tool_args=None, text="")

    @property
    def last_named_args(self) -> dict[str, Any] | None:
        """Return the named args dict from the last prediction, if any."""
        if not self.trace:
            return None
        last = self.trace[-1]
        return last.get("args")
