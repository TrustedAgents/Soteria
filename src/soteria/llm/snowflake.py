"""Snowflake Cortex LLM Provider for DSPy.

Uses the OpenAI Python client directly (not litellm) to avoid hostname
lowercasing issues that cause SSL certificate mismatches with Snowflake's
OpenAI-compatible API endpoint.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Optional

import dspy

logger = logging.getLogger(__name__)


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

    AVAILABLE_MODELS = [
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-sonnet-4",
        "claude-haiku-4-5",
    ]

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
        self._kwargs = kwargs
        self._client = None

        # DSPy LM attributes
        self.history: list[dict] = []
        self.kwargs = kwargs

        # Initialize the provider name for DSPy compatibility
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

        # Merge kwargs
        call_kwargs = {**self._kwargs, **kwargs}
        temperature = call_kwargs.pop("temperature", 0.7)
        max_tokens = call_kwargs.pop("max_tokens", 4096)
        # Cap max_tokens for Snowflake (some models have lower limits)
        max_tokens = min(max_tokens, 16000)

        # Remove DSPy-specific parameters that shouldn't go to the OpenAI client
        dspy_params = ["lm", "signature", "demos", "config", "cache"]
        for param in dspy_params:
            call_kwargs.pop(param, None)

        # Remove parameters that Snowflake doesn't support
        call_kwargs.pop("reasoning_effort", None)

        logger.debug(
            f"Snowflake request: model={self.model}, "
            f"messages={len(messages)}, temp={temperature}"
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_completion_tokens=max_tokens,
                temperature=temperature,
                **call_kwargs,
            )

            # Extract content
            content = response.choices[0].message.content or ""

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
                "kwargs": {"temperature": temperature, "max_tokens": max_tokens},
                "usage": usage,
                "raw_response": response,
            })

            return [content]

        except Exception as e:
            logger.error(f"Snowflake request failed: {e}")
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
