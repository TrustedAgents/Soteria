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

2. For tool_args_json, pass a JSON array of positional arguments.  When a plan
   variable holds the value you need, you MUST reference it with its variable name
   instead of the concrete value (e.g., `balance`). Only use literal
   values (numbers, strings) for constants that are NOT tracked by the plan.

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
        desc="Response received from the PGAS system on the previous action, e.g., runtime errors"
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
            "JSON array of positional arguments for the tool.  "
            "Use string of variable names (e.g. \"balance\", \"query\") to reference variables in the plan "
            "Remember that \"$__result__\" is a specially reserved for tool outputs."
            "String literals in arguments must be enclosed in an additional pair of single quotes to distinguish them from variable references."
            "Expressions must be put into a single string. Please see the following example"
            "Example: [\"amount\", 10] or [\"query\", \"limit\", \"'this_is_a_string_literal'\", \"'string2' + variable1 + 'string2'\"]"
        )
    )
    response: str = dspy.OutputField(
        desc="Prose response or reasoning.  Always fill this field."
    )


# ---------------------------------------------------------------------------
# DSPy module
# ---------------------------------------------------------------------------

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
        current_ctx = {
            "plan_context": plan_context,
            "available_actions": ", ".join(actions)
        }
        pred = self._predict(
            plan_context=plan_context,
            history=self.trace,
            system_msg=system_msg,
            available_actions=current_ctx["available_actions"]
        )

        current_ctx.update({**pred})
        self.trace.messages.append(current_ctx)

        raw_name = pred.tool_name.strip()

        if raw_name == "__none__":
            return ToolCallPrediction(tool_name=None, tool_args=None, text=pred.response)

        # Parse positional args from JSON array
        try:
            args_list: list[Any] = json.loads(pred.tool_args_json)
            if not isinstance(args_list, list):
                raise ValueError("Expected JSON array")
            tool_args = tuple(args_list)
        except (json.JSONDecodeError, ValueError):
            # Malformed JSON — fall back to no-tool-call so the guardrail
            # reports the error rather than crashing.
            return ToolCallPrediction(tool_name=None, tool_args=None, text=pred.response)

        return ToolCallPrediction(tool_name=raw_name, tool_args=tool_args, text=pred.response)
