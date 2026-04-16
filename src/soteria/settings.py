"""Soteria settings — loads configuration from .soteria/settings.json.

Settings file search order (walks up from cwd to repo root):
1. .soteria/settings.json in the current working directory
2. .soteria/settings.json in parent directories (up to filesystem root)

Example .soteria/settings.json::

    {
        "default": "anthropic",
        "providers": {
            "openai": {
                "model": "openai/gpt-4o",
                "api_key_env": "OPENAI_KEY"
            },
            "anthropic": {
                "model": "anthropic/claude-sonnet-4-20250514",
                "api_key_env": "ANTHROPIC_API_KEY"
            },
            "snowflake": {
                "model": "snowflake/claude-opus-4-6",
                "api_key": "<your-snowflake-programmatic-access-token>",
                "base_url": "https://<your-account>.snowflakecomputing.com/api/v2/cortex/v1"
            }
        }
    }

The ``default`` field selects which provider to use.  Each provider entry
has a ``model`` string and an ``api_key_env`` naming the environment variable
that holds the API key (keeping secrets out of the JSON file).

For Snowflake Cortex, use ``api_key`` directly (programmatic access token)
and ``base_url`` for the Cortex endpoint.

Override the default at runtime with ``--model`` on the CLI or by passing
``model=`` to ``configure_lm`` / ``create_lm``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from loguru import logger


_SETTINGS_DIR = ".soteria"
_SETTINGS_FILE = "settings.json"


def _find_settings_file() -> Path | None:
    """Walk up from cwd looking for .soteria/settings.json."""
    cur = Path.cwd().resolve()
    for parent in [cur, *cur.parents]:
        candidate = parent / _SETTINGS_DIR / _SETTINGS_FILE
        if candidate.is_file():
            return candidate
        if parent == parent.parent:
            break
    return None


def _resolve_provider(settings: dict[str, Any], provider_key: str | None = None) -> dict[str, Any]:
    """Resolve a provider config from settings, returning a flat dict with model/api_key/etc.

    If *provider_key* is given, looks up that provider.  Otherwise uses ``settings["default"]``.
    """
    providers = settings.get("providers", {})
    if not providers:
        # Flat format (no providers block) — return settings as-is
        return settings

    key = provider_key or settings.get("default")
    if not key:
        # No default set — pick the first provider
        key = next(iter(providers))
    if key not in providers:
        available = list(providers.keys())
        raise ValueError(
            f"Provider '{key}' not found in .soteria/settings.json. "
            f"Available providers: {available}"
        )
    return dict(providers[key])


def load_settings(provider: str | None = None) -> dict[str, Any]:
    """Load settings from .soteria/settings.json.

    Parameters
    ----------
    provider : str | None
        Provider key to select (e.g. ``"openai"``, ``"anthropic"``).
        When ``None``, uses the ``default`` field from settings.

    Returns an empty dict if no settings file is found.
    """
    path = _find_settings_file()
    if path is None:
        return {}
    logger.debug(f"Loading settings from {path}")
    with open(path) as f:
        raw = json.load(f)

    settings = _resolve_provider(raw, provider)

    # Resolve api_key_env → api_key
    if "api_key_env" in settings and "api_key" not in settings:
        env_var = settings["api_key_env"]
        api_key = os.environ.get(env_var)
        if api_key:
            settings["api_key"] = api_key
        else:
            logger.warning(
                f"Settings reference env var '{env_var}' via api_key_env, "
                f"but it is not set."
            )

    return settings


def resolve_api_key(
    model: str | None = None,
    api_key: str | None = None,
) -> str | None:
    """Resolve an API key from explicit value, settings, or environment.

    Resolution order:
    1. Explicit *api_key* argument (returned as-is if not None)
    2. ``api_key`` from settings file (matching provider inferred from *model*)
    3. Provider-specific environment variable inferred from *model*
    4. Generic environment variable fallback
    """
    if api_key:
        return api_key

    # Infer provider key from model string for settings lookup
    if model and "/" in model:
        provider_key = model.split("/")[0].lower()
    else:
        provider_key = None

    # Try settings file
    settings = load_settings(provider=provider_key)
    if settings.get("api_key"):
        return settings["api_key"]

    # Fall back to environment variables
    provider = provider_key or ""
    if provider == "anthropic":
        return os.environ.get("ANTHROPIC_API_KEY")
    elif provider == "openai":
        return os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
    elif provider == "azure":
        return (
            os.environ.get("AZURE_API_KEY")
            or os.environ.get("AZURE_OPENAI_API_KEY")
            or os.environ.get("OPENAI_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
    elif provider == "snowflake":
        return os.environ.get("SNOWFLAKE_API_KEY")
    else:
        return (
            os.environ.get("OPENAI_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("AZURE_API_KEY")
            or os.environ.get("AZURE_OPENAI_API_KEY")
        )


def resolve_base_url(
    model: str | None = None,
    base_url: str | None = None,
) -> str | None:
    """Resolve a base URL from explicit value or settings.

    For Snowflake Cortex, the base_url is required and comes from settings.

    Resolution order:
    1. Explicit *base_url* argument (returned as-is if not None)
    2. ``base_url`` from settings file (matching provider inferred from *model*)
    """
    if base_url:
        return base_url

    # Infer provider key from model string for settings lookup
    if model and "/" in model:
        provider_key = model.split("/")[0].lower()
    else:
        provider_key = None

    # Try settings file
    settings = load_settings(provider=provider_key)
    return settings.get("base_url")
