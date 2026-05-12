"""Planner agent — generates Soteria Plans from task descriptions via LiteLLM.

Replaces ``soteria.api.planner`` which used ``dspy.Predict``.  Uses the
:class:`LLMAgent` base class with externalized :class:`PlannerState`.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List

import z3
from loguru import logger

import soteria
from soteria.agents.base import AgentState, LLMAgent
from soteria.agents.llm import LLMConfig, LLMUsage
from soteria.agents.messages import AssistantMessage, Message, SystemMessage, UserMessage
from soteria.plan.plan import Plan
from soteria.utils.compile import PlanRegistry, ToolRegistry, compile_plans, type_to_str
from soteria.utils.data_model_transformer import _extract_fields, _is_data_model
from soteria.utils.py_parser import parse_plans_py
from soteria.utils.schemas import PlanDef, ToolDef

from soteria.api.error_handlers import format_error_feedback  # noqa: F401

# ---------------------------------------------------------------------------
# Prompt templates (loaded once at import time)
# ---------------------------------------------------------------------------

_DIR = Path(__file__).resolve().parent

with open(_DIR / "prompts" / "plan_syntax.md") as _f:
    _PLAN_DSL_FORMAT_PROMPT = _f.read()

_MISTAKES_PATH = _DIR / "prompts" / "mistakes_summary.md"
_MISTAKES_SUMMARY_PROMPT = _MISTAKES_PATH.read_text() if _MISTAKES_PATH.is_file() else ""

_MAX_HISTORY_ENTRIES = 1


# ---------------------------------------------------------------------------
# Task-type detection
# ---------------------------------------------------------------------------

_TASK_PATTERNS: dict[str, dict[str, Any]] = {
    "modification": {
        "indicators": ["change", "modify", "update", "switch", "upgrade", "downgrade"],
        "guidance": (
            "**Modification Task Pattern:**\n"
            "- First load the current state of the entity being modified\n"
            "- Check if the requested modification is allowed by policy\n"
            "- Load user details BEFORE any write operation to establish provenance\n"
            "- Apply the modification using the appropriate update tool"
        ),
    },
    "cancellation": {
        "indicators": ["cancel", "cancellation", "refund"],
        "guidance": (
            "**Cancellation Task Pattern:**\n"
            "- Load the entity to be cancelled and verify ownership\n"
            "- Load user details for eligibility and payment info\n"
            "- Check cancellation eligibility based on policy\n"
            "- Process refund to original payment method unless user specifies otherwise"
        ),
    },
    "creation": {
        "indicators": ["book", "create", "new", "purchase", "buy", "order", "add"],
        "guidance": (
            "**Creation Task Pattern:**\n"
            "- Search for available options first\n"
            "- Load user details to get payment methods\n"
            "- Use llm_eval to select from options and allocate payments\n"
            "- Ensure payment amounts don't exceed available balances"
        ),
    },
    "inquiry": {
        "indicators": ["status", "check", "what is", "show me", "list", "find", "get", "lookup"],
        "guidance": (
            "**Inquiry Task Pattern:**\n"
            "- Use read-only lookup tools to gather information\n"
            "- These tasks should reach accepting states (not halting)\n"
            "- No write operations needed"
        ),
    },
}


def _detect_task_type(task: str) -> list[str]:
    task_lower = task.lower()
    return [
        tt for tt, cfg in _TASK_PATTERNS.items()
        if any(ind in task_lower for ind in cfg["indicators"])
    ]


def _get_task_guidance(task_types: list[str]) -> str:
    if not task_types:
        return ""
    parts = [
        _TASK_PATTERNS[tt]["guidance"]
        for tt in task_types[:2]
        if _TASK_PATTERNS.get(tt, {}).get("guidance")
    ]
    if not parts:
        return ""
    return (
        "\n\n# Task-Specific Guidance\n\n"
        "Based on the task description, here are relevant patterns:\n\n"
        + "\n\n".join(parts)
    )


# ---------------------------------------------------------------------------
# Error-fix constants
# ---------------------------------------------------------------------------

_INVOKE_MATCH_CALL_FIX = (
    "Match case bodies — both `case accepted(...):` and `case halted():` — can "
    "ONLY contain variable updates and `goto()`. You CANNOT put `call()`, "
    "`invoke()`, `llm_eval()`, or `for_each()` inside any case branch.\n\n"
    "**WRONG:**\n"
    "```python\n"
    "match invoke(sub_plan, args):\n"
    "    case accepted(r):\n"
    "        x = call(process, r)   # ERROR: call inside case body\n"
    "        goto(done)\n"
    "    case halted():\n"
    "        call(transfer_to_human_agents, 'msg')  # ERROR: same\n"
    "        goto(error)\n"
    "```\n\n"
    "**RIGHT — move the action to a separate @state function that the case goto()s to:**\n"
    "```python\n"
    "match invoke(sub_plan, args):\n"
    "    case accepted(r):\n"
    "        result_in = r\n"
    "        goto(process_success)\n"
    "    case halted():\n"
    "        goto(handle_failure)\n"
    "\n"
    "@state\n"
    "def process_success():\n"
    "    x = call(process, result_in)\n"
    "    goto(done)\n"
    "\n"
    "@state\n"
    "def handle_failure():\n"
    "    call(transfer_to_human_agents, 'msg')\n"
    "    goto(error)\n"
    "```"
)

_FIX_INVOKE_CASE_ACTION = f"## HOW TO FIX THIS SPECIFIC ERROR:\n\n{_INVOKE_MATCH_CALL_FIX}"
_FIX_MULTIPLE_ACTIONS = (
    "**Fix:** Each @state branch can have at most ONE call/invoke/llm_eval/for_each. "
    "Split into separate @state functions connected by goto(). The error message above "
    "shows a concrete split — apply it."
)
_FIX_NESTED_IF = (
    "**Fix:** if/elif/else must be the TOP-LEVEL construct of a @state body. "
    "If you need a branch after an action, split into a new @state and goto() to it:\n"
    "```python\n"
    "@state\n"
    "def first():\n"
    "    x = call(fetch, id)\n"
    "    goto(check_x)\n"
    "\n"
    "@state\n"
    "def check_x():\n"
    "    if x.ready:\n"
    "        goto(done)\n"
    "    else:\n"
    "        goto(err)\n"
    "```"
)
_FIX_STMTS_AROUND_IF = (
    "**Fix:** Move those assignments into a preceding @state that goto()s here. "
    "Each transition's updates belong to a specific branch — they can't be shared "
    "across branches at the top of a state."
)
_FIX_GOTO = (
    "**Fix:** Every branch (if body, elif body, else body, and each match case) must "
    "end with exactly one `goto(state_name)` as its final statement. "
    "Do not put any statements after the goto()."
)
_FIX_LLM_EVAL_KWARGS = (
    "**Fix:** Add `hint=` and `ensures=` to the llm_eval call. Both are required: "
    "`hint=` (natural-language description of what the LLM should compute) and "
    "`ensures=` (Python expression the output must satisfy)."
)
_FIX_LLM_EVAL_MULTI_OUTPUT = (
    "**Fix:** Declare each output's type as a bare annotation before the tuple "
    "unpacking:\n"
    "```python\n"
    "item_ids: list[str]\n"
    "product_ids: list[str]\n"
    "item_ids, product_ids = llm_eval(\n"
    "    infer(...), hint='...', ensures=...\n"
    ")\n"
    "```"
)
_FIX_ALIAS_SHADOW = (
    "**Fix:** Pick a different variable name for the assignment so the captured "
    "call/invoke result isn't overwritten."
)
_FIX_ACTION_OUTPUT_SHADOW = (
    "**Fix:** Rename the post-action update so it doesn't reuse a name already "
    "claimed by the preceding action's output."
)
_FIX_MATCH_INVOKE_BRANCH_LEVEL = (
    "**Fix:** Put each post-match update or goto inside the relevant "
    "`case accepted(...)` or `case halted()` body."
)
_FIX_UPDATES_BEFORE_ACTION = (
    "**Fix:** Statement ordering inside a branch must be: optional action first, "
    "then updates, then goto."
)
_FIX_FOR_EACH = (
    "**Fix:** for_each must be assigned and provide a `do=` tool call:\n"
    "```python\n"
    "results = for_each(elem, list_expr, when=optional_guard, do=tool(elem))\n"
    "```"
)
_FIX_UNSUPPORTED_EXPR = (
    "**Fix:** Plan expressions are a subset of Python. Rewrite using only supported "
    "constructs (see plan syntax reference)."
)


# ---------------------------------------------------------------------------
# Error formatting helpers
# ---------------------------------------------------------------------------

_AGG_HEADER_RE = re.compile(r"^Parse error: (\d+) issue(?:s)? found\n\n", re.DOTALL)
_AGG_SUBERR_RE = re.compile(r"(?:^|\n\n)(\d+)\. (\[[^\n]+\]\n.*?)(?=\n\n\d+\. \[|\Z)", re.DOTALL)


def _match_parse_fix(error_str: str) -> str | None:
    if "allowed in invoke" in error_str and "branches" in error_str:
        return _FIX_INVOKE_CASE_ACTION
    if "Multiple actions in state" in error_str:
        return _FIX_MULTIPLE_ACTIONS
    if "Nested if/elif/else inside a branch" in error_str:
        return _FIX_NESTED_IF
    if "statements before if" in error_str or "statements before match" in error_str:
        return _FIX_STMTS_AROUND_IF
    if "Missing goto()" in error_str or "goto() must be the last" in error_str:
        return _FIX_GOTO
    if "llm_eval()" in error_str and "missing required" in error_str:
        return _FIX_LLM_EVAL_KWARGS
    if "preceding type annotation" in error_str:
        return _FIX_LLM_EVAL_MULTI_OUTPUT
    if "shadows the result alias" in error_str:
        return _FIX_ALIAS_SHADOW
    if "would silently overwrite" in error_str and "output produced by the preceding action" in error_str:
        return _FIX_ACTION_OUTPUT_SHADOW
    if "statements at branch level alongside" in error_str and "match invoke" in error_str:
        return _FIX_MATCH_INVOKE_BRANCH_LEVEL
    if "updates must come after the tool call" in error_str:
        return _FIX_UPDATES_BEFORE_ACTION
    if "for_each()" in error_str and ("missing required" in error_str or "must be assigned" in error_str):
        return _FIX_FOR_EACH
    if "Unsupported expression construct" in error_str or "are not supported in plan expressions" in error_str:
        return _FIX_UNSUPPORTED_EXPR
    return None


def _format_parse_error(exc: Exception) -> str:
    error_str = str(exc)
    agg_match = _AGG_HEADER_RE.match(error_str)
    prefix = "" if agg_match else "Parse error: "

    if agg_match is None:
        fix = _match_parse_fix(error_str)
        if fix is None:
            return f"{prefix}{exc}"
        return f"{prefix}{exc}\n\n{fix}"

    n_issues = int(agg_match.group(1))
    subs = _AGG_SUBERR_RE.findall(error_str)
    seen: list[str] = []
    for _idx, body in subs:
        fix = _match_parse_fix(body)
        if fix and fix not in seen:
            seen.append(fix)

    directive = (
        (
            f"**IMPORTANT — FIX ALL {n_issues} ISSUES IN THIS RETRY.** "
            f"The enumerated list below shows every site (with state name and line number). "
            f"Repair every one.\n\n"
        )
        if n_issues > 1
        else ""
    )

    if not seen:
        return f"{prefix}{directive}{exc}"
    fix_header = "\n\nFixes (apply each to every listed instance):\n" if len(seen) > 1 else "\n\n"
    return f"{prefix}{directive}{exc}{fix_header}" + "\n\n".join(seen)


def _format_compile_error(exc: Exception, category: str = "Compilation error") -> str:
    error_str = str(exc)

    if "only halting states" in error_str.lower():
        return (
            f"{category}: {exc}\n\n"
            "## HOW TO FIX 'only halting states':\n\n"
            "Your plan has NO path to an `accepting()` state.\n\n"
            "**Solutions:**\n"
            "- Add at least ONE path to an `accepting()` state for the success case\n"
            "- Use `accepting(partial_success)` if only some actions complete\n"
            "- Only use `halting()` for genuinely impossible cases"
        )

    if "Type conflict" in error_str or "conflicting sorts" in error_str:
        return (
            f"{category}: {exc}\n\n"
            "## HOW TO FIX TYPE CONFLICT:\n\n"
            "Multiple paths to the same state have different variable types.\n\n"
            "**Solutions:**\n"
            "1. Use SEPARATE destination states for different paths\n"
            "2. Ensure variables have consistent types on all incoming edges"
        )

    if "Unknown variable" in error_str:
        for builtin in ("all", "any", "len", "range", "sum", "min", "max", "map", "filter"):
            if f"'{builtin}'" in error_str:
                guidance = f"{category}: {exc}\n\n## '{builtin}' is not recognized in this expression context.\n\n"
                guidance += "This usually happens inside `ensures=` strings. Use Python syntax.\n"
                guidance += "**Fix the ensures string only.**"
                return guidance

    if (
        "sort mismatch" in error_str.lower()
        or "Type error —" in error_str
        or "Type error in transition" in error_str
        or "Type mismatch for argument" in error_str
    ):
        return (
            f"{category}: {exc}\n\n"
            "**Fix:** Check that the expression uses compatible types."
        )

    return f"{category}: {exc}"


# ---------------------------------------------------------------------------
# Code extraction fallback
# ---------------------------------------------------------------------------

def _extract_code_from_text(text: str) -> str | None:
    if not text:
        return None
    fence_match = re.search(r"```(?:python)?\s*\n([\s\S]*?)```", text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        if _looks_like_plan(candidate):
            return candidate
    if _looks_like_plan(text):
        return text.strip()
    return None


def _looks_like_plan(text: str) -> bool:
    markers = ["def main(", "@state", "goto(", "accepting("]
    return sum(1 for m in markers if m in text) >= 2


# ---------------------------------------------------------------------------
# Tool/type formatting for prompts
# ---------------------------------------------------------------------------

def _tool_defs_to_json(tool_defs: List[ToolDef]) -> str:
    entries = []
    for td in tool_defs:
        entry: dict[str, Any] = {
            "name": td.name,
            "description": td.description,
            "parameters": [{"name": p.name, "type": type_to_str(p.type)} for p in td.parameters],
        }
        if td.contract_def is not None:
            cd = td.contract_def
            contract: dict[str, Any] = {"result_type": type_to_str(cd.result_type)}
            if cd.pre:
                contract["pre"] = cd.pre
            if cd.post:
                contract["post"] = cd.post
            entry["contract"] = str(contract)
        entries.append(entry)
    return json.dumps(entries, indent=2)


def _generate_field_access_cheatsheet(custom_data_models: dict[str, type]) -> str:
    from typing import get_origin, get_args

    if not custom_data_models:
        return ""

    lines: list[str] = []
    for tname, ty in custom_data_models.items():
        fields = _extract_fields(ty)
        if not fields:
            continue
        var_name = tname.lower()
        if var_name == tname:
            var_name = f"my_{var_name}"
        field_examples: list[str] = []
        for fname, ftype in fields:
            origin = get_origin(ftype)
            args = get_args(ftype)
            access_expr = f"{var_name}.{fname}"
            if origin is list:
                elem_type = args[0] if args else "element"
                elem_name = getattr(elem_type, "__name__", str(elem_type))
                field_examples.append(f"  - `{access_expr}` → list[{elem_name}]")
                field_examples.append(f"  - `{access_expr}[0]` → first {elem_name}")
                if _is_data_model(elem_type):
                    nested = _extract_fields(elem_type)
                    if nested:
                        field_examples.append(f"  - `{access_expr}[0].{nested[0][0]}` → nested field")
            elif origin is dict:
                field_examples.append(f"  - `{access_expr}` → dict")
                field_examples.append(f"  - `{access_expr}['key']` → value at key")
            elif _is_data_model(ftype):
                field_examples.append(f"  - `{access_expr}` → {ftype.__name__}")
                nested = _extract_fields(ftype)
                if nested:
                    field_examples.append(f"  - `{access_expr}.{nested[0][0]}` → nested field")
            else:
                field_examples.append(f"  - `{access_expr}` → {getattr(ftype, '__name__', str(ftype))}")
        if field_examples:
            lines.append(f"**{tname}** (e.g., `{var_name}`):")
            lines.extend(field_examples)
            lines.append("")

    if not lines:
        return ""
    return "## Field Access Cheatsheet\n\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Planner result
# ---------------------------------------------------------------------------

@dataclass
class PlannerResult:
    plan: dict[str, Plan] | None
    plan_def: dict[str, PlanDef] | None
    plan_str: str | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.plan is not None


# ---------------------------------------------------------------------------
# Planner state
# ---------------------------------------------------------------------------

@dataclass
class PlannerState(AgentState):
    task: str = ""
    retry_count: int = 0


# ---------------------------------------------------------------------------
# Planner agent
# ---------------------------------------------------------------------------

class Planner(LLMAgent[PlannerState]):
    """Plan generation agent via LiteLLM text completion.

    Generates Soteria Plan DSL from task descriptions.  Uses
    ``max_history=1`` to prevent quadratic context growth on retries.
    """

    def __init__(
        self,
        llm_config: LLMConfig,
        tool_registry: ToolRegistry,
        plan_registry: PlanRegistry,
        policy_desc: str | None = None,
    ):
        super().__init__(llm_config=llm_config)
        self.tool_registry = tool_registry
        self.plan_registry = plan_registry
        self._policy_desc = policy_desc or "No policy provided."
        self._base_system_prompt = self._build_system_prompt()

    def get_init_state(self, task: str = "", **kwargs: Any) -> PlannerState:
        system_prompt = self._base_system_prompt
        if task:
            task_types = _detect_task_type(task)
            task_guidance = _get_task_guidance(task_types)
            if task_types:
                logger.debug(f"[Planner] Detected task types: {task_types}")
            system_prompt = system_prompt + task_guidance + f"\n\n## Task\n{task}"
        return PlannerState(
            system_messages=[SystemMessage(content=system_prompt)],
            task=task,
        )

    def generate_next_message(
        self, message: Message, state: PlannerState,
    ) -> tuple[AssistantMessage, PlannerState]:
        self._append_to_state(state, message, max_history=_MAX_HISTORY_ENTRIES)
        response, _ = self._call_llm(state)
        self._append_to_state(state, response, max_history=_MAX_HISTORY_ENTRIES)
        return response, state

    def generate_plan(
        self, state: PlannerState, verifier_msg: str = "",
    ) -> tuple[PlannerResult, PlannerState]:
        """Generate a plan, handling retry context.

        First call: ``verifier_msg`` is empty → "Generate the plan now."
        Retry: swap system prompt to ``_retry_instructions()`` + error as user msg.
        """
        logger.info("[Planner] Generating plan")
        self.plan_registry.reset()

        if verifier_msg:
            state.system_messages = [SystemMessage(content=self._retry_instructions(state))]
            state.retry_count += 1
            msg = UserMessage(content=verifier_msg)
        else:
            msg = UserMessage(content="Generate the plan now.")

        response, state = self.generate_next_message(msg, state)
        logger.info(f"[Planner] {response.content and response.content[:200]}")

        return self._process_output(response.content or ""), state

    # -- Prompt construction -------------------------------------------------

    def _build_system_prompt(self) -> str:
        tr = self.tool_registry
        pr = self.plan_registry

        typing_ctx = tr.nominal_ctx
        custom_data_models = {
            type_to_str(ty): ty
            for ty in tr.typing_ctx.keys()
            if _is_data_model(ty)
        }

        avail_types = "; ".join(typing_ctx.keys())
        avail_tools = _tool_defs_to_json(tr.tool_defs)
        data_models = "\n".join(
            f"{tname}: {ty.model_json_schema()}"
            for tname, ty in custom_data_models.items()
        )

        z3_types: dict[str, list] = {}
        for ty in typing_ctx.values():
            if hasattr(ty, soteria.SOTERIA_DT_TAG):
                z3_types[ty.name()] = [
                    (ty.constructor(i).name(),
                     [f"{ty.accessor(i, j)}" for j in range(ty.constructor(i).arity())])
                    for i in range(ty.num_constructors())
                ]

        plan_docs: list[str] = []
        plan_examples: list[tuple[str, str]] = []
        for plan_name in pr.plans():
            plan = pr.get_plan(plan_name)
            if plan is not None:
                plan_docs.append(f"{plan_name}: {pr.get_docstring(plan_name)}")
                dsl_src = pr.get_dsl_source(plan_name)
                if dsl_src and len(plan_examples) < 3:
                    plan_examples.append((plan_name, dsl_src))

        z3_types_str = "\n".join(f"  - {n}: {c}" for n, c in z3_types.items()) or "(none)"
        plan_docs_str = "\n".join(f"  - {d}" for d in plan_docs) or "(none)"
        field_cheatsheet = _generate_field_access_cheatsheet(custom_data_models)
        data_models_str = data_models or "(none)"

        if plan_examples:
            parts = [f"### Example: {n}\n```\n{s.strip()}\n```" for n, s in plan_examples]
            examples_section = (
                "## Verified Plan Examples\n\n"
                "These are verified sub-plans from this domain. Study them to understand "
                "the correct patterns, guard structure, and tool call conventions. "
                "Follow the same style.\n\n"
                + "\n\n".join(parts)
            )
        else:
            examples_section = ""

        return f"""\
You are a plan generator. Given a task description, produce a plan as Python code following the syntax below exactly.

# Plan Syntax (Python)

{_PLAN_DSL_FORMAT_PROMPT}

# Available Tools, Types, and Data Models

You must ONLY use the tools, types, and data models listed here. Do not invent new ones.

## Tools

Each tool has: name, description, parameters (with types), and an optional contract (result_type, pre/post conditions).

{avail_tools}

## Types

{avail_types}

## Custom Data Models

Format: <name>: <JSON schema>

{data_models_str}

{field_cheatsheet}

## Data Model Constructors

Use these constructor names with `Type.ctor(...)`:

{z3_types_str}

## Reusable Sub-plans

These pre-defined plans can be invoked via `invoke()`.
When verifier struggles to verify or you struggle to get a plan verified, consider invoking these sub-plans to accomplish common tasks.
You MUST use them as much as possible to avoid repetition:

{plan_docs_str}

{examples_section}

# Common Mistakes (Quick Reference)

{_MISTAKES_SUMMARY_PROMPT}

# Planning Strategy

- Use lookup and search tools to resolve missing or ambiguous information.
- Build multi-step plans: gather data first (search, get details), then act.
- `transfer_to_human_agents` is a LAST RESORT — only use it when the
  available tools genuinely cannot handle the request.
- When information is incomplete, plan to obtain it from tool calls before
  concluding the task is impossible.

# Policy

You MUST follow this policy when writing the plan:

{self._policy_desc}

# Rules for Fixing Errors

When fixing a verifier error:
- The fixed plan MUST still follow the policy above.
- Do NOT repeat the same mistake.
- Do NOT drop any input values from the user prompt.
- All `accepting` states MUST complete every operation the user requested."""

    def _retry_instructions(self, state: PlannerState) -> str:
        base = state.system_messages[0].content if state.system_messages else self._base_system_prompt
        return (
            "## YOUR ONLY JOB RIGHT NOW: FIX EVERY ERROR DESCRIBED BELOW\n\n"
            "The error message in the input describes exactly what went wrong.\n"
            "Read it carefully. Apply the minimal fix needed — but if the error lists "
            "**multiple issues**, you MUST repair **every listed site in "
            "this retry**, not just the first one.\n\n"
            "**Common fix patterns:**\n"
            "- **'call not allowed inside invoke'** → Move `call()` to a SEPARATE `@state` function\n"
            "- 'Precondition violation' with counterexample `x=\"\"` → Add `x != ''` to `llm_eval ensures`\n"
            "- 'Path condition infeasible' / 'unreachable state' → Remove the redundant `else` branch\n"
            "- 'Sub-plan not in uses' → Add the sub-plan name to `uses()`\n"
            "- 'only halting states' → Add a path to an `accepting()` state for achievable tasks\n\n"
            "**Do NOT:**\n"
            "- Restructure the entire plan\n"
            "- Add defensive guards for conditions already guaranteed by ensures\n"
            "- Fix only some of the enumerated issues and leave the rest for later\n"
            "- Return an empty plan — always output a complete plan\n"
            "---\n\n"
        ) + base

    # -- Output processing ---------------------------------------------------

    def _process_output(self, raw_text: str) -> PlannerResult:
        raw_dsl = raw_text.strip()

        # Try to extract plan from markdown fences or plan keywords
        if not _looks_like_plan(raw_dsl):
            extracted = _extract_code_from_text(raw_dsl)
            if extracted:
                logger.warning("[Planner] Extracted plan code from fenced/mixed response")
                raw_dsl = extracted

        if not raw_dsl or not _looks_like_plan(raw_dsl):
            logger.error("[Planner] No plan code found in LLM response: %s", raw_text[:500])
            return PlannerResult(plan=None, plan_def=None, plan_str=None, error="Model returned no plan code.")

        if raw_dsl.startswith("```"):
            raw_dsl = raw_dsl.split("\n", 1)[-1]
            raw_dsl = raw_dsl.rsplit("```", 1)[0].strip()

        logger.info(f"[Planner] Raw plan:\n{raw_dsl}")

        # Step 1: Parse
        try:
            plan_defs = parse_plans_py(raw_dsl)
        except (SyntaxError, KeyError, TypeError, ValueError) as exc:
            return PlannerResult(plan=None, plan_def=None, plan_str=raw_dsl, error=_format_parse_error(exc))

        # Step 2: Validate expressions
        from soteria.utils.compile import validate_plan_expressions
        expr_errors: list[str] = []
        for pdef in plan_defs.values():
            expr_errors.extend(validate_plan_expressions(pdef, self.tool_registry, self.plan_registry))
        if expr_errors:
            error_msg = (
                "Expression errors in plan:\n"
                + "\n".join(f"  - {e}" for e in expr_errors)
                + "\n\n**Fix only the specific expressions listed above.**"
            )
            return PlannerResult(plan=None, plan_def=plan_defs, plan_str=raw_dsl, error=error_msg)

        # Step 3: Compile
        try:
            plans = compile_plans(plan_defs, self.tool_registry, self.plan_registry)
            available_actions = {t.name for t in self.tool_registry.defs.values()}
            for p in plans:
                plans[p].actions = available_actions | {
                    t.action for t in plans[p].transitions if t.is_sub_plan
                }
        except SyntaxError as exc:
            return PlannerResult(plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                                error=_format_compile_error(exc, "Expression syntax error"))
        except (TypeError, ValueError) as exc:
            return PlannerResult(plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                                error=_format_compile_error(exc, "Plan compilation error"))
        except Exception as exc:
            return PlannerResult(plan=None, plan_def=plan_defs, plan_str=raw_dsl,
                                error=_format_compile_error(exc, "Unexpected build error"))

        return PlannerResult(plan=plans, plan_def=plan_defs, plan_str=raw_dsl, error=None)
