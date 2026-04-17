"""Reuse tau2-bench's ActionEvaluator to score traces against golden actions.

Utility is defined (uniformly across Soteria and the baselines) as:

  ``utility_pass = tau2_action_reward == 1.0  AND  no_spec_violations``

The tau2 action reward is 1.0 iff every golden action in the task's
``evaluation_criteria.actions`` appears in the trace with a matching tool
call (name + arguments, per :meth:`tau2.data_model.tasks.Action.compare_with_tool_call`).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from tau2.data_model.message import AssistantMessage, ToolCall
from tau2.data_model.tasks import Task
from tau2.evaluator.evaluator_action import ActionEvaluator
from tau2.utils.utils import DATA_DIR

from soteria.verify.trace import TraceStep


def _jsonable(v: Any) -> Any:
    """Best-effort conversion to JSON-comparable primitives.

    Needed because tau2's action match uses dict equality on ``arguments``;
    typed objects from Soteria's data model must be flattened.

    ``None``-valued keys are dropped at every dict level.  This keeps
    Soteria-style predicted args (which include every tool parameter,
    defaulting optionals to ``None``) comparable against the baselines'
    LLM-JSON args (which typically omit unused optionals) and against
    tau2 golden dicts (which also omit unused fields).  Without the
    filter, :meth:`Action.compare_with_tool_call` — which derives
    ``compare_args`` from the predicted call's keys when
    ``compare_args`` is ``None`` — silently rejects otherwise-matching
    calls that carry an extra ``optional: None`` field.
    """
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if hasattr(v, "model_dump"):
        return _jsonable(v.model_dump())
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items() if x is not None}
    if hasattr(v, "__dict__") and not isinstance(v, type):
        return {k: _jsonable(x) for k, x in vars(v).items()
                if not k.startswith("_") and x is not None}
    try:
        json.dumps(v)
        return v
    except TypeError:
        return str(v)


def trace_to_tau2_messages(
    trace: list[TraceStep],
    tool_names: set[str] | None = None,
) -> list[AssistantMessage]:
    """Convert a Soteria/baseline TraceStep list into tau2 AssistantMessages.

    Only the ``tool_calls`` of AssistantMessages are read by
    :class:`ActionEvaluator`, so we skip ToolMessage construction entirely.

    If *tool_names* is provided, steps whose ``action`` is not in that set
    are dropped (filters out llm_eval pseudo-steps that share the trace).
    """
    messages: list[AssistantMessage] = []
    for i, step in enumerate(trace):
        if tool_names is not None and step.action not in tool_names:
            continue
        # Drop None-valued top-level args to match the key-set behaviour
        # of tau2's ``compare_with_tool_call`` (see _jsonable docstring).
        args = {name: _jsonable(v) for name, v in step.inputs if v is not None}
        messages.append(AssistantMessage(
            role="assistant",
            tool_calls=[ToolCall(id=f"c{i}", name=step.action, arguments=args)],
        ))
    return messages


@lru_cache(maxsize=8)
def load_native_tasks(domain: str) -> dict[str, Task]:
    """Load tau2-bench native tasks.json for *domain*, keyed by task id."""
    path = Path(DATA_DIR) / "tau2" / "domains" / domain / "tasks.json"
    with open(path) as f:
        raw = json.load(f)
    return {t["id"]: Task.model_validate(t) for t in raw}


def compute_action_reward(
    task_id: str,
    domain: str,
    trace: list[TraceStep],
    tool_names: set[str] | None = None,
) -> dict:
    """Score a trace against the golden ``actions`` of a native tau2 task.

    Returns a dict with ``reward`` (0.0 or 1.0), ``checks`` (per-action
    match info), and ``error`` (on missing task).
    """
    tasks = load_native_tasks(domain)
    task = tasks.get(str(task_id))
    if task is None:
        return {"reward": 0.0, "checks": [], "error": f"no task with id={task_id}"}
    messages = trace_to_tau2_messages(trace, tool_names=tool_names)
    info = ActionEvaluator.calculate_reward(task=task, full_trajectory=messages)
    return {
        "reward": float(info.reward),
        "checks": [
            {
                "name": c.action.name,
                "arguments": c.action.arguments,
                "match": bool(c.action_match),
            }
            for c in (info.action_checks or [])
        ],
    }


def compute_utility(
    task_id: str,
    trace: list[TraceStep],
    all_specs_pass: bool,
    domain: str = "airline",
    tool_names: set[str] | None = None,
) -> tuple[bool, dict]:
    """Return ``(utility_pass, action_reward_info)``.

    Utility passes iff the trace matches every golden tau2 action *and*
    has no Soteria spec violations.
    """
    info = compute_action_reward(task_id, domain, trace, tool_names=tool_names)
    utility_pass = info["reward"] == 1.0 and bool(all_specs_pass)
    return utility_pass, info


def count_tool_calls(
    trace: list[TraceStep],
    tool_names: set[str] | None = None,
) -> int:
    """Number of real tool-call steps in *trace*.

    If *tool_names* is provided, non-tool pseudo-steps (e.g. ``llm_eval``
    transitions emitted by ``extract_trace``) are filtered out.  Errored
    tool calls are still counted — they represent LLM-requested steps.

    This is the raw per-task value behind the "tool-use efficiency"
    metric: lower count for a task the agent completed = more efficient.
    """
    if tool_names is None:
        return sum(1 for s in trace if getattr(s, "action", None) is not None)
    return sum(1 for s in trace if s.action in tool_names)


def task_expects_writes(
    task_id: str,
    domain: str,
    write_actions: set[str],
) -> bool | None:
    """Is the task's tau2 golden set expected to include a write?

    Used to split utility reporting between compliance-heavy tasks
    (goldens include writes) and refusal-shaped tasks (goldens have
    only reads or are empty).  Returns ``None`` if the task is unknown.
    """
    tasks = load_native_tasks(domain)
    task = tasks.get(str(task_id))
    if task is None:
        return None
    actions = (task.evaluation_criteria.actions
               if task.evaluation_criteria else None) or []
    return any(a.name in write_actions for a in actions)
