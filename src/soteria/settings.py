"""Soteria settings — loads configuration from .soteria/settings.json.

Settings file search order (walks up from cwd to repo root):
1. .soteria/settings.json in the current working directory
2. .soteria/settings.json in parent directories (up to filesystem root)

Example .soteria/settings.json::

    {
        "default": "snowflake",
        "providers": {
            "openai": {
                "model": "openai/gpt-4o",
                "api_key": "<your-openai-api-key>"
            },
            "anthropic": {
                "model": "anthropic/claude-sonnet-4-20250514",
                "api_key": "<your-anthropic-api-key>"
            },
            "snowflake": {
                "model": "snowflake/claude-opus-4-6",
                "api_key": "<your-snowflake-programmatic-access-token>",
                "base_url": "https://<your-account>.snowflakecomputing.com/api/v2/cortex/v1"
            },
            "openrouter": {
                "api_key": "<your-openrouter-api-key>"
            }
        }
    }

The ``default`` field selects which provider to use. Each provider entry
needs an ``api_key`` and optionally a ``model``. Snowflake also requires
``base_url`` for the Cortex endpoint. OpenRouter needs only ``api_key``
(the model is passed via ``--model openrouter/google/gemini-3-flash``).

The optional ``max_completion_tokens`` top-level field overrides the
default maximum output tokens for the Snowflake LM (default: 65536).
Example::

    {
        "max_completion_tokens": 65536,
        "providers": { ... }
    }

The optional ``verifier_backend`` field selects the verification backend
(``"z3"`` or ``"dafny"``; default ``"dafny"``).  The ``dafny_config``
section configures the Dafny executable path and extra arguments.

Override the default at runtime with ``--model`` on the CLI or by passing
``model=`` to ``configure_lm`` / ``create_lm``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


_SETTINGS_DIR = ".soteria"
_SETTINGS_FILE = "settings.json"


def _normalize_snowflake_url(url: str) -> str:
    """Replace underscores with dashes in the hostname only.

    Snowflake SSL certs are issued for dash-separated account names.
    Only the hostname is touched — userinfo, port, and path are preserved.
    """
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    if "_" not in hostname:
        return url
    fixed_hostname = hostname.replace("_", "-")
    # Rebuild netloc preserving userinfo and port
    netloc = fixed_hostname
    if parsed.port:
        netloc = f"{fixed_hostname}:{parsed.port}"
    if parsed.username:
        userinfo = parsed.username
        if parsed.password:
            userinfo = f"{userinfo}:{parsed.password}"
        netloc = f"{userinfo}@{netloc}"
    return urlunparse(parsed._replace(netloc=netloc))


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


def _load_raw_settings() -> dict[str, Any]:
    """Load the raw settings dict (before provider resolution)."""
    path = _find_settings_file()
    if path is None:
        return {}
    with open(path) as f:
        return json.load(f)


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

    return _resolve_provider(raw, provider)


def _provider_key_from_model(model: str | None) -> str | None:
    """Extract a lowercase provider key from a ``provider/model`` string."""
    if model and "/" in model:
        return model.split("/")[0].lower()
    return None


def resolve_api_key(
    model: str | None = None,
    api_key: str | None = None,
) -> str | None:
    """Resolve an API key from explicit value or settings.json.

    Resolution order:
    1. Explicit *api_key* argument (returned as-is if not None)
    2. ``api_key`` from .soteria/settings.json (matching provider inferred from *model*)

    if no API key is found, returns None. Callers should instruct users to
    add the key to .soteria/settings.json.
    """
    if api_key:
        return api_key

    provider_key = _provider_key_from_model(model)
    settings = load_settings(provider=provider_key)
    return settings.get("api_key")


def get_settings_error_message(provider: str | None = None) -> str:
    """Generate a helpful error message with settings.json format example.

    Parameters
    ----------
    provider : str | None
        Provider name (e.g., "openai", "anthropic", "snowflake").

    Returns
    -------
    str
        Error message with example settings.json format.
    """
    provider = provider or "your-provider"

    if provider == "snowflake":
        example = '''{
  "default": "snowflake",
  "providers": {
    "snowflake": {
      "model": "snowflake/claude-opus-4-6",
      "api_key": "<your-snowflake-jwt-token>",
      "base_url": "https://<your-account>.snowflakecomputing.com/api/v2/cortex/v1"
    }
  }
}'''
    elif provider == "openai":
        example = '''{
  "default": "openai",
  "providers": {
    "openai": {
      "model": "openai/gpt-4o",
      "api_key": "<your-openai-api-key>"
    }
  }
}'''
    elif provider == "anthropic":
        example = '''{
  "default": "anthropic",
  "providers": {
    "anthropic": {
      "model": "anthropic/claude-sonnet-4-20250514",
      "api_key": "<your-anthropic-api-key>"
    }
  }
}'''
    elif provider == "openrouter":
        example = '''{
  "default": "openrouter",
  "providers": {
    "openrouter": {
      "api_key": "<your-openrouter-api-key>"
    }
  }
}'''
    else:
        example = '''{
  "default": "<provider>",
  "providers": {
    "<provider>": {
      "model": "<provider>/<model-name>",
      "api_key": "<your-api-key>"
    }
  }
}'''

    return f"""No API key found for provider '{provider}'.

Create or update .soteria/settings.json with:

{example}

Alternatively, pass --api_key on the command line."""


def resolve_base_url(
    model: str | None = None,
    base_url: str | None = None,
) -> str | None:
    """Resolve a base URL from explicit value or settings.

    Resolution order:
    1. Explicit *base_url* argument (returned as-is if not None)
    2. ``base_url`` from settings file (matching provider inferred from *model*)
    """
    if not base_url:
        settings = load_settings(provider=_provider_key_from_model(model))
        base_url = settings.get("base_url")

    if base_url and _provider_key_from_model(model) == "snowflake":
        base_url = _normalize_snowflake_url(base_url)
    return base_url


def setup_litellm_env(model: str | None = None) -> None:
    """Set environment variables for litellm based on settings.json.

    This function reads credentials from .soteria/settings.json and sets
    the appropriate environment variables that litellm expects. This ensures
    that litellm (used by tau2-bench and other libraries) can find the correct
    API credentials.

    Call this early in your script to configure litellm before any API calls.

    Parameters
    ----------
    model : str | None
        Model string in ``provider/name`` format (e.g., ``snowflake/claude-opus-4-6``).
        Provider is extracted from the prefix. If None, uses the default provider.
    """
    provider = _provider_key_from_model(model)
    try:
        settings = load_settings(provider=provider)
    except ValueError:
        # Provider not configured in settings.json — env vars may already be
        # set by a prior call (e.g., Snowflake setup also sets OPENAI_API_KEY).
        logger.debug(f"Provider '{provider}' not found in settings.json, skipping litellm env setup")
        return

    api_key = settings.get("api_key")
    base_url = settings.get("base_url")

    if not provider:
        provider = settings.get("model", "").split("/")[0].lower() if settings.get("model") else None

    if provider == "openai":
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        if base_url:
            os.environ["OPENAI_API_BASE"] = base_url

    elif provider == "anthropic":
        if api_key:
            os.environ["ANTHROPIC_API_KEY"] = api_key

    elif provider == "snowflake":
        # litellm expects SNOWFLAKE_JWT for the API key
        if api_key:
            os.environ["SNOWFLAKE_JWT"] = api_key
        if base_url:
            base_url = _normalize_snowflake_url(base_url)
            os.environ["SNOWFLAKE_API_BASE"] = base_url
            # Extract account_id from base_url for litellm
            import re
            match = re.match(r"https://([^.]+)\.snowflakecomputing\.com", base_url)
            if match:
                os.environ["SNOWFLAKE_ACCOUNT_ID"] = match.group(1)

        # Also set OpenAI env vars so that litellm can call the Snowflake
        # endpoint as an OpenAI-compatible API (used by tau2's user simulator
        # via the openai/ model prefix).
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        if base_url:
            os.environ["OPENAI_API_BASE"] = base_url

        # Disable SSL verification for litellm when using Snowflake.
        # litellm lowercases hostnames internally, which causes SSL certificate
        # mismatch errors with Snowflake endpoints that have mixed-case hostnames.
        # Only applies when SNOWFLAKE_DISABLE_SSL_VERIFY=1 is set (opt-in).
        if os.environ.get("SNOWFLAKE_DISABLE_SSL_VERIFY", "").strip() in ("1", "true", "yes"):
            try:
                import litellm as _litellm
                _litellm.ssl_verify = False
                logger.debug("Disabled litellm SSL verification for Snowflake (SNOWFLAKE_DISABLE_SSL_VERIFY=1)")
            except ImportError:
                pass

    elif provider == "azure":
        if api_key:
            os.environ["AZURE_API_KEY"] = api_key
        if base_url:
            os.environ["AZURE_API_BASE"] = base_url

    elif provider == "openrouter":
        if api_key:
            os.environ["OPENROUTER_API_KEY"] = api_key
            os.environ["OPENAI_API_KEY"] = api_key

    else:
        # Generic fallback
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        if base_url:
            os.environ["OPENAI_API_BASE"] = base_url


# ---------------------------------------------------------------------------
# Verifier backend
# ---------------------------------------------------------------------------

def resolve_count_encoding() -> str:
    """Resolve the count_at_most/at_least/equals encoding.

    ``"quantifier"``: expand to existential quantifiers (default for Z3).
    ``"seq_count"``: use recursive ``list_count_uf`` (default for Dafny).

    Derived from ``verifier_backend``: Dafny uses ``"seq_count"``,
    Z3 uses ``"quantifier"``.  Can be overridden explicitly via
    ``count_encoding`` in ``.soteria/settings.json``.
    """
    raw = _load_raw_settings()
    explicit = raw.get("count_encoding")
    if explicit is not None:
        return explicit
    backend = raw.get("verifier_backend", "dafny")
    return "seq_count" if backend == "dafny" else "quantifier"


def resolve_verifier_backend(override: str | None = None) -> str:
    """Resolve the verifier backend (``"z3"`` or ``"dafny"``).

    Resolution order:
    1. Explicit *override* argument (returned as-is if not None).
    2. ``verifier_backend`` field in ``.soteria/settings.json``.
    3. Default: ``"dafny"``.
    """
    if override is not None:
        result = override.lower()
    else:
        raw = _load_raw_settings()
        result = raw.get("verifier_backend", "dafny").lower()
    if result not in ("z3", "dafny"):
        raise ValueError(
            f"Unknown verifier backend {result!r}. Must be 'z3' or 'dafny'."
        )
    return result


# ---------------------------------------------------------------------------
# Dafny configuration
# ---------------------------------------------------------------------------

@dataclass
class DafnyConfig:
    """Configuration for the Dafny verification backend."""
    dafny_path: str = "dafny"
    arguments: list[str] = field(default_factory=list)


def load_dafny_config() -> DafnyConfig:
    """Load Dafny configuration from ``.soteria/settings.json``.

    Reads the ``dafny_config`` section.  Falls back to defaults (``dafny``
    on PATH, no extra arguments) when the section or file is absent.

    Example ``dafny_config``::

        {
            "dafny_config": {
                "dafny_path": "/usr/local/bin/dafny",
                "arguments": ["--cores:4", "--verification-time-limit:30"]
            }
        }
    """
    raw = _load_raw_settings()
    section = raw.get("dafny_config", {})
    return DafnyConfig(
        dafny_path=section.get("dafny_path", "dafny"),
        arguments=section.get("arguments", []),
    )
