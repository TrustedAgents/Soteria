"""LiteLLM wrapper for Soteria agents.

Thin wrapper around ``litellm.completion()`` that handles message
conversion, tool schema formatting, Snowflake routing, and
token/cost tracking.  Replaces all ``dspy.Predict()`` and ``dspy.LM``
usage in the framework.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import litellm
from litellm import completion
from pydantic import Field, create_model

from soteria.agents.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    UserMessage,
    from_litellm_response,
    to_litellm_dicts,
)

logger = logging.getLogger(__name__)

litellm.drop_params = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    """Configuration for an LLM instance.

    Both ``temperature`` and ``max_tokens`` default to *None*, which
    delegates to LiteLLM / the provider's defaults.
    """

    model: str
    api_key: str | None = None
    api_base: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    extra_kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, model: str | None = None, **overrides: Any) -> LLMConfig:
        """Load configuration from ``.soteria/settings.json``.

        Parameters
        ----------
        model : str | None
            Model identifier (e.g. ``"openai/gpt-4o"``).  If *None*,
            uses the default provider from settings.
        **overrides
            Override any config field (temperature, max_tokens, etc.).
        """
        from soteria.settings import load_settings, resolve_api_key, resolve_base_url

        settings = load_settings(provider=_provider_key(model))
        resolved_model = model or settings.get("model", "")
        if not resolved_model:
            raise ValueError(
                "No model specified and no default in .soteria/settings.json"
            )
        return cls(
            model=resolved_model,
            api_key=resolve_api_key(model=resolved_model),
            api_base=resolve_base_url(model=resolved_model),
            **overrides,
        )


def _provider_key(model: str | None) -> str | None:
    if model and "/" in model:
        return model.split("/")[0].lower()
    return None


# ---------------------------------------------------------------------------
# Usage tracking
# ---------------------------------------------------------------------------

@dataclass
class LLMUsage:
    """Accumulated token usage and cost.

    All fields are optional — set to *None* when measurement is
    unavailable (e.g. when the provider doesn't report usage).
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost: float | None = None

    def __iadd__(self, other: LLMUsage) -> LLMUsage:
        self.prompt_tokens = _add_optional(self.prompt_tokens, other.prompt_tokens)
        self.completion_tokens = _add_optional(self.completion_tokens, other.completion_tokens)
        self.cost = _add_optional(self.cost, other.cost)
        return self

    @property
    def total_tokens(self) -> int | None:
        if self.prompt_tokens is None and self.completion_tokens is None:
            return None
        return (self.prompt_tokens or 0) + (self.completion_tokens or 0)


def _add_optional(a: int | float | None, b: int | float | None) -> int | float | None:
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


# ---------------------------------------------------------------------------
# Snowflake direct routing
# ---------------------------------------------------------------------------

def _is_snowflake(model: str) -> bool:
    return model.startswith("snowflake/")


def _snowflake_generate(
    config: LLMConfig,
    litellm_messages: list[dict[str, Any]],
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
) -> Any:
    """Route through OpenAI client directly to bypass litellm hostname lowercasing."""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI package required for Snowflake. Run: pip install openai")

    api_base = (config.api_base or "").rstrip("/")
    model_name = config.model
    if model_name.startswith("snowflake/"):
        model_name = model_name[len("snowflake/"):]

    from soteria.settings import _normalize_snowflake_url
    if api_base:
        api_base = _normalize_snowflake_url(api_base)

    client = OpenAI(api_key=config.api_key, base_url=api_base, timeout=600.0)

    call_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": litellm_messages,
    }
    if config.temperature is not None:
        call_kwargs["temperature"] = config.temperature
    if config.max_tokens is not None:
        call_kwargs["max_completion_tokens"] = config.max_tokens
    if tools:
        call_kwargs["tools"] = tools
        if tool_choice:
            call_kwargs["tool_choice"] = tool_choice

    try:
        response = client.chat.completions.create(**call_kwargs)
    except TypeError:
        if "max_completion_tokens" in call_kwargs:
            val = call_kwargs.pop("max_completion_tokens")
            call_kwargs["max_tokens"] = val
            response = client.chat.completions.create(**call_kwargs)
        else:
            raise

    return response


# ---------------------------------------------------------------------------
# LLM-eval tool schema
# ---------------------------------------------------------------------------

def _resolve_type_str(type_str: str, type_ctx: dict[str, type] | None = None) -> type:
    """Resolve a DSL type string to a Python type.

    Compiles a stub function ``def _f(x: <type_str>): pass`` in a
    namespace containing *type_ctx*, then uses ``get_type_hints()``
    to resolve the annotation.  This leverages Python's own type
    system for compound types like ``list[FlightInfo]``.
    """
    from typing import get_type_hints as _gth

    ns: dict[str, Any] = {"__builtins__": __builtins__}
    if type_ctx:
        ns.update(type_ctx)
    code = f"def _f(x: {type_str}) -> None: pass"
    try:
        exec(compile(code, "<type_resolve>", "exec"), ns)  # noqa: S102
        hints = _gth(ns["_f"], globalns=ns, localns=ns)
        return hints["x"]
    except Exception:
        return str


def llm_eval_spec_to_tool_schema(
    spec: Any,
    type_ctx: dict[str, type] | None = None,
) -> dict[str, Any]:
    """Convert a compiled ``LLMEvalSpec`` to an OpenAI tool schema.

    Builds a Pydantic model from the spec's output fields and uses
    ``model_json_schema()`` for the parameter schema.

    Parameters
    ----------
    spec : LLMEvalSpec
        Compiled llm_eval specification with output_names / output_type_strs.
    type_ctx : dict[str, type] | None
        Mapping from DSL type strings to Python types, used to resolve
        complex types like ``"Reservation"`` or ``"list[FlightInfo]"``.
        Typically ``ToolRegistry.nominal_pyty_ctx``.
    """
    fields: dict[str, Any] = {}
    for name, type_str in zip(spec.output_names, spec.output_type_strs):
        py_type = _resolve_type_str(type_str, type_ctx)
        fields[name] = (py_type, Field(...))
    result_model = create_model("llm_eval_result", **fields)

    return {
        "type": "function",
        "function": {
            "name": "llm_eval_result",
            "description": f"Return computed values. {spec.hint or ''}".strip(),
            "parameters": result_model.model_json_schema(),
        },
    }


# ---------------------------------------------------------------------------
# Main generate function
# ---------------------------------------------------------------------------

def generate(
    config: LLMConfig,
    messages: list[Message],
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    **kwargs: Any,
) -> tuple[AssistantMessage, LLMUsage]:
    """Call an LLM and return a parsed ``AssistantMessage`` + usage.

    Handles:
    - Message conversion via ``to_litellm_dicts()``
    - Snowflake routing (OpenAI client directly, bypassing litellm hostname bug)
    - Cost calculation
    - Retry on transient errors (litellm's built-in ``num_retries``)
    """
    litellm_messages = to_litellm_dicts(messages)

    if _is_snowflake(config.model):
        response = _snowflake_generate(
            config, litellm_messages,
            tools=tools, tool_choice=tool_choice,
        )
        assistant_msg = _parse_openai_response(response)
    else:
        call_kwargs: dict[str, Any] = {**config.extra_kwargs, **kwargs}
        if config.temperature is not None:
            call_kwargs["temperature"] = config.temperature
        if config.max_tokens is not None:
            call_kwargs["max_tokens"] = config.max_tokens
        if config.api_key:
            call_kwargs["api_key"] = config.api_key
        if config.api_base:
            call_kwargs["api_base"] = config.api_base

        if tools and tool_choice is None:
            tool_choice = "auto"

        response = completion(
            model=config.model,
            messages=litellm_messages,
            tools=tools or None,
            tool_choice=tool_choice if tools else None,
            **call_kwargs,
        )
        assistant_msg = from_litellm_response(response)

    usage = LLMUsage(
        prompt_tokens=(assistant_msg.usage or {}).get("prompt_tokens"),
        completion_tokens=(assistant_msg.usage or {}).get("completion_tokens"),
        cost=assistant_msg.cost,
    )

    return assistant_msg, usage


def _parse_openai_response(response: Any) -> AssistantMessage:
    """Parse a raw OpenAI-client response into an AssistantMessage."""
    import uuid as _uuid

    message = response.choices[0].message
    content = message.content

    tool_calls_out: list[ToolCall] | None = None
    if getattr(message, "tool_calls", None):
        tool_calls_out = []
        for tc in message.tool_calls:
            args_raw = tc.function.arguments
            try:
                arguments = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
            except json.JSONDecodeError:
                arguments = {"_raw": args_raw}
            tool_calls_out.append(ToolCall(
                id=tc.id or str(_uuid.uuid4()),
                name=tc.function.name,
                arguments=arguments,
            ))

    usage_dict: dict[str, int] | None = None
    if getattr(response, "usage", None):
        usage_dict = {
            "prompt_tokens": response.usage.prompt_tokens or 0,
            "completion_tokens": response.usage.completion_tokens or 0,
        }

    return AssistantMessage(
        content=content,
        tool_calls=tool_calls_out if tool_calls_out else None,
        usage=usage_dict,
    )


# ---------------------------------------------------------------------------
# LLM-eval helper
# ---------------------------------------------------------------------------

def make_llm_eval_tool_fn(config: LLMConfig, type_ctx: dict[str, type] | None = None):
    """Create an ``llm_eval_fn`` using LiteLLM tool calling.

    The returned callable accepts an ``LLMEvalSpec`` and context bindings,
    and uses the precomputed tool schema to force structured output via
    function calling — no JSON parsing or retry loop needed.

    Parameters
    ----------
    config : LLMConfig
        LLM configuration.
    type_ctx : dict[str, type] | None
        Type context for resolving compound DSL type strings (e.g.
        ``"list[FlightInfo]"``).  Typically ``ToolRegistry.nominal_pyty_ctx``.
    """
    def fn(
        spec: Any,
        context_bindings: dict[str, Any],
        last_error: str | None = None,
    ) -> dict[str, Any]:
        tool = llm_eval_spec_to_tool_schema(spec, type_ctx=type_ctx)

        context_str = "\n".join(f"{k} = {v}" for k, v in context_bindings.items())
        prompt = f"{spec.hint}\n\nConstraints: {spec.ensures_str}\n\nContext:\n{context_str}"
        if last_error:
            prompt += f"\n\n[Previous attempt failed: {last_error}. Fix the output.]"

        msgs: list[Message] = [
            SystemMessage(content="Analyze the context and compute the requested values."),
            UserMessage(content=prompt),
        ]

        response, _ = generate(
            config, msgs,
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": "llm_eval_result"}},
        )

        if response.is_tool_call():
            return response.tool_calls[0].arguments  # type: ignore[union-attr]

        try:
            return json.loads(response.content or "{}")
        except json.JSONDecodeError:
            raise ValueError(f"LLM returned non-JSON: {(response.content or '')[:200]}")

    return fn
