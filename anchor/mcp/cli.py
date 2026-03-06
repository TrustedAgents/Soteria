"""
CLI for the Anchor MCP server.

Usage:
    python -m anchor.mcp init [--dir DIR]
    python -m anchor.mcp serve [--transport stdio|http|sse] [--port PORT] [--settings PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_SETTINGS_FILE = "anchor_settings.json"

DEFAULT_SETTINGS = {
    "model": {
        "provider": "anthropic",
        "name": "claude-sonnet-4-20250514",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "server": {
        "transport": "stdio",
        "host": "0.0.0.0",
        "port": 8000,
    },
}


_PROVIDER_API_KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "ollama": "",
}


def _api_key_env(provider: str) -> str:
    """Return the conventional API key env var name for a provider."""
    return _PROVIDER_API_KEY_ENV.get(provider.lower(), f"{provider.upper()}_API_KEY")


def cmd_init(args: argparse.Namespace) -> None:
    """Create a settings.json file with default configuration."""
    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings_path = out_dir / DEFAULT_SETTINGS_FILE

    if settings_path.exists() and not args.force:
        print(f"Settings file already exists: {settings_path}")
        print("Use --force to overwrite.")
        sys.exit(1)

    # Apply CLI overrides
    settings = json.loads(json.dumps(DEFAULT_SETTINGS))
    if args.provider:
        settings["model"]["provider"] = args.provider
        settings["model"]["api_key_env"] = _api_key_env(args.provider)
    if args.model:
        settings["model"]["name"] = args.model

    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Created {settings_path}")
    print(json.dumps(settings, indent=2))


def cmd_serve(args: argparse.Namespace) -> None:
    """Start the Anchor MCP server."""
    # Load settings
    settings_path = Path(args.settings)
    settings = dict(DEFAULT_SETTINGS)
    if settings_path.exists():
        with open(settings_path) as f:
            user_settings = json.load(f)
        _deep_merge(settings, user_settings)
        print(f"Loaded settings from {settings_path}")
    else:
        print(f"No settings file at {settings_path}, using defaults.")

    # CLI overrides
    transport = args.transport or settings["server"]["transport"]
    port = args.port or settings["server"]["port"]
    host = args.host or settings["server"]["host"]

    # Import and configure server
    from .server import mcp

    # Run
    transport_kwargs = {}
    if transport in ("http", "sse", "streamable-http"):
        transport_kwargs["host"] = host
        transport_kwargs["port"] = port

    print(f"Starting Anchor MCP server (transport={transport})")
    mcp.run(transport=transport, **transport_kwargs)


def _deep_merge(base: dict, override: dict) -> None:
    """Merge override into base in place (recursive)."""
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="anchor-mcp",
        description="Anchor MCP Server — plan verification and guarded execution.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── init ──────────────────────────────────────────────────────────
    init_parser = subparsers.add_parser(
        "init",
        help="Create a settings file with default configuration.",
    )
    init_parser.add_argument(
        "--dir", default=".",
        help="Directory to create the settings file in (default: current dir).",
    )
    init_parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing settings file.",
    )
    init_parser.add_argument(
        "--provider", default=None,
        help="Model provider (e.g., anthropic, openai, ollama).",
    )
    init_parser.add_argument(
        "--model", default=None,
        help="Model name (e.g., claude-sonnet-4-20250514, gpt-4o).",
    )

    # ── serve ─────────────────────────────────────────────────────────
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the Anchor MCP server.",
    )
    serve_parser.add_argument(
        "--transport", default=None,
        choices=["stdio", "http", "sse", "streamable-http"],
        help="Transport protocol (default: from settings or stdio).",
    )
    serve_parser.add_argument(
        "--host", default=None,
        help="Host to bind to for HTTP transports (default: 0.0.0.0).",
    )
    serve_parser.add_argument(
        "--port", default=None, type=int,
        help="Port for HTTP transports (default: 8000).",
    )
    serve_parser.add_argument(
        "--settings", default=DEFAULT_SETTINGS_FILE,
        help=f"Path to settings file (default: {DEFAULT_SETTINGS_FILE}).",
    )

    args = parser.parse_args(argv)

    if args.command == "init":
        cmd_init(args)
    elif args.command == "serve":
        cmd_serve(args)


if __name__ == "__main__":
    main()
