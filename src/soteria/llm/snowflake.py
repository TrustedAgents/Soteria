"""Snowflake Cortex LLM Provider for DSPy.

Uses the OpenAI Python client directly (not litellm) to avoid hostname
lowercasing issues that cause SSL certificate mismatches with Snowflake's
OpenAI-compatible API endpoint.
"""

from __future__ import annotations

from typing import Any, List, Optional

import dspy
from loguru import logger

# Default max_completion_tokens when not overridden by caller or settings.
# Snowflake Cortex API hard limit is 64000; keep a small margin.
_DEFAULT_MAX_COMPLETION_TOKENS = 63000


def _resolve_max_completion_tokens() -> int:
    """Read max_completion_tokens from .soteria/settings.json, else use default."""
    try:
        from soteria.settings import _load_raw_settings
        raw = _load_raw_settings()
        val = raw.get("max_completion_tokens")
        if val is not None:
            return int(val)
    except Exception:
        pass
    return _DEFAULT_MAX_COMPLETION_TOKENS


class SnowflakeLM(dspy.LM):
    """DSPy LM that uses OpenAI client directly for Snowflake Cortex.

    This provider uses the OpenAI Python SDK directly instead of going through
    litellm, which avoids the hostname lowercasing issue that causes SSL
    certificate verification failures with Snowflake endpoints.

    Parameters
    ----------
    model : str
        Model name (e.g., "claude-sonnet-4", "claude-opus-4-6").
        The "snowflake/" prefix is optional and will be stripped.
    api_key : str
        Snowflake programmatic access token.
    api_base : str
        Cortex OpenAI endpoint URL.
    timeout : float
        Request timeout in seconds (default: 600).
    **kwargs
        Additional parameters passed to chat completions.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        api_base: str,
        timeout: float = 600.0,
        **kwargs: Any,
    ):
        # Strip "snowflake/" prefix if present
        if model.startswith("snowflake/"):
            model = model[len("snowflake/"):]

        self.model = model
        self._api_key = api_key
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout
        self._client = None

        self.history: list[dict] = []
        self.kwargs = kwargs
        self.provider = "snowflake"

    def _get_client(self):
        """Get or create the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self._api_key,
                    base_url=self._api_base,
                    timeout=self._timeout,
                )
            except ImportError:
                raise ImportError(
                    "OpenAI package not installed. Run: pip install openai"
                )
        return self._client

    def __call__(
        self,
        prompt: Optional[str] = None,
        messages: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> list[str]:
        """Generate completions using Snowflake Cortex.

        Parameters
        ----------
        prompt : str | None
            Simple text prompt (converted to user message).
        messages : list[dict] | None
            Chat messages in OpenAI format.
        **kwargs
            Override parameters for this call.

        Returns
        -------
        list[str]
            List of completion strings.
        """
        client = self._get_client()

        # Build messages
        if messages is None:
            messages = []
        if prompt:
            messages = [{"role": "user", "content": prompt}] + messages

        call_kwargs = {**self.kwargs, **kwargs}
        temperature = call_kwargs.pop("temperature", 0.7)
        # Snowflake API uses max_completion_tokens (not max_tokens).
        # Check both keys; prefer an explicit value over the default.
        max_tokens_val = call_kwargs.pop("max_tokens", None)
        max_comp_val = call_kwargs.pop("max_completion_tokens", None)
        if max_tokens_val is not None:
            max_completion_tokens = max_tokens_val
        elif max_comp_val is not None:
            max_completion_tokens = max_comp_val
        else:
            # Check settings.json for a configured default
            max_completion_tokens = _resolve_max_completion_tokens()
        # Cap for Snowflake endpoint (API hard limit is 64000)
        max_completion_tokens = min(max_completion_tokens, 64000)

        for param in ("lm", "signature", "demos", "config", "cache", "reasoning_effort"):
            call_kwargs.pop(param, None)

        total_chars = sum(len(m.get("content", "") or "") for m in messages)
        logger.debug(
            f"Snowflake request: model={self.model}, "
            f"messages={len(messages)}, chars={total_chars}, temp={temperature}, "
            f"max_completion_tokens={max_completion_tokens}"
        )

        try:
            # Prefer max_completion_tokens (OpenAI SDK >=1.0); fall back to
            # max_tokens for older SDK versions that don't support it.
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=max_completion_tokens,
                    temperature=temperature,
                    **call_kwargs,
                )
            except TypeError:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_completion_tokens,
                    temperature=temperature,
                    **call_kwargs,
                )

            # Extract content — Claude 4 thinking models may put the answer in
            # reasoning_content when content is empty. Also log finish_reason.
            choice = response.choices[0]
            finish = getattr(choice, "finish_reason", "unknown")
            content = choice.message.content or ""
            if not content:
                # Try reasoning_content (extended thinking)
                reasoning = getattr(choice.message, "reasoning_content", None)
                if reasoning:
                    content = reasoning
                    logger.debug(f"[SnowflakeLM] content was empty, using reasoning_content ({len(content)} chars)")
                else:
                    logger.warning(
                        f"[SnowflakeLM] model returned empty content "
                        f"(finish_reason={finish!r}, "
                        f"prompt_tokens={getattr(response.usage, 'prompt_tokens', '?')}, "
                        f"completion_tokens={getattr(response.usage, 'completion_tokens', '?')})"
                    )

            # Record in history for DSPy compatibility
            usage = {}
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            self.history.append({
                "prompt": messages,
                "response": content,
                "kwargs": {"temperature": temperature, "max_completion_tokens": max_completion_tokens},
                "usage": usage,
                "raw_response": response,
            })

            return [content]

        except Exception:
            logger.exception("Snowflake request failed")
            raise

    def inspect_history(self, n: int = 1) -> list[dict]:
        """Return the last n entries from history."""
        return self.history[-n:] if self.history else []


def is_snowflake_model(model: str) -> bool:
    """Check if a model string refers to a Snowflake endpoint."""
    return model.startswith("snowflake/")


def create_snowflake_lm(
    model: str,
    api_key: str | None = None,
    api_base: str | None = None,
    **kwargs: Any,
) -> SnowflakeLM:
    """Create a Snowflake LM from settings or explicit parameters.

    Parameters
    ----------
    model : str
        Model name (with or without "snowflake/" prefix).
    api_key : str | None
        API key. Falls back to settings file.
    api_base : str | None
        Base URL. Falls back to settings file.
    **kwargs
        Additional LM parameters.

    Returns
    -------
    SnowflakeLM
    """
    from soteria.settings import resolve_api_key, resolve_base_url

    # Resolve from .soteria/settings.json if not provided
    if api_key is None:
        api_key = resolve_api_key(model=model)
    if api_base is None:
        api_base = resolve_base_url(model=model)

    if not api_key:
        raise ValueError(
            "No Snowflake API key found. Set it in .soteria/settings.json "
            "under providers.snowflake.api_key"
        )
    if not api_base:
        raise ValueError(
            "No Snowflake base URL found. Set it in .soteria/settings.json "
            "under providers.snowflake.base_url"
        )

    return SnowflakeLM(
        model=model,
        api_key=api_key,
        api_base=api_base,
        **kwargs,
    )
