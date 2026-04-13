"""Executor module — single-step plan-following agent via DSPy."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import dspy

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
