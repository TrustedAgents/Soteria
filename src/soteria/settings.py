"""Local settings and credentials: ``.soteria/settings.json``.

Soteria never calls a model itself: a host builds its own client and passes it to
a provider. This module is where such a host finds the key for that client, so
that no key is written in code, on a command line, or in a tracked file.

The key of a provider (``"openrouter"``, ``"portkey"``, ...) is the first of:

1. the value the caller passes;
2. the settings file, when one exists: the environment variable named by
   ``providers.<provider>.api_key_env``, then ``providers.<provider>.api_key``;
3. the environment variable ``<PROVIDER>_API_KEY``, such as ``PORTKEY_API_KEY``.

The settings file is ``$SOTERIA_SETTINGS`` if that is set, otherwise the nearest
``.soteria/settings.json`` in the working directory or a directory above it.
``.soteria/settings.template.json`` shows the format::

    {"providers": {"openrouter": {"api_key": "..."},
                   "openai": {"api_key_env": "MY_OPENAI_KEY"},
                   "portkey": {"api_key": "...", "base_url": "https://api.portkey.ai/v1",
                               "extra_headers": {"x-portkey-config": "..."}}}}

``connection(provider)`` returns the key together with the entry's ``base_url``
and ``extra_headers``, for a client that needs them.

A file that holds a key must be readable by its owner only (``chmod 600``); a key
is not taken from a file that others can read. No error raised here contains a
key or any other content of the file. ``python -m soteria.settings [PROVIDER ...]``
reports where each key would come from, without printing it.
"""

import json
import os
import re
import stat
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

SETTINGS_DIRECTORY = ".soteria"
SETTINGS_FILE = "settings.json"
SETTINGS_VARIABLE = "SOTERIA_SETTINGS"


class SettingsError(ValueError):
    """Settings are missing or unusable. The message never contains a key."""


@dataclass(frozen=True)
class Settings:
    """One settings file. Its text form shows provider names, never values."""

    path: Path | None = None
    data: Mapping = field(default_factory=dict, repr=False)

    def __repr__(self):
        return f"Settings(path={str(self.path)!r}, providers={sorted(self.providers)})"

    @property
    def providers(self) -> Mapping:
        providers = self.data.get("providers", {})
        if not isinstance(providers, Mapping):
            raise SettingsError(f"{self.path}: 'providers' must be an object")
        return providers

    def provider(self, name: str) -> Mapping:
        """The entry of one provider (model, base URL, key fields), or an empty one."""
        entry = self.providers.get(name, {})
        if not isinstance(entry, Mapping):
            raise SettingsError(f"{self.path}: providers.{name} must be an object")
        return entry

    @property
    def private(self) -> bool:
        """Whether only the owner can read the file (always true off POSIX)."""
        if self.path is None or os.name != "posix":
            return True
        return not stat.S_IMODE(self.path.stat().st_mode) & (stat.S_IRWXG | stat.S_IRWXO)


def find_settings(start: Path | None = None, environ: Mapping | None = None) -> Path | None:
    """``$SOTERIA_SETTINGS``, else the nearest ``.soteria/settings.json`` at or above ``start``."""
    environ = os.environ if environ is None else environ
    named = environ.get(SETTINGS_VARIABLE)
    if named:
        return Path(named).expanduser()
    directory = Path.cwd() if start is None else Path(start)
    directory = directory.resolve()
    for parent in (directory, *directory.parents):
        candidate = parent / SETTINGS_DIRECTORY / SETTINGS_FILE
        if candidate.is_file():
            return candidate
    return None


def load_settings(path: Path | None = None, *, environ: Mapping | None = None) -> Settings:
    """The settings at ``path``, or the ones ``find_settings`` locates; empty if none exist.

    A file that was named, by argument or by ``$SOTERIA_SETTINGS``, must exist.
    """
    path = Path(path).expanduser() if path is not None else find_settings(environ=environ)
    if path is None:
        return Settings()
    try:
        data = json.loads(path.read_text())
    except OSError as exc:
        raise SettingsError(f"{path}: cannot read settings ({type(exc).__name__})") from None
    except ValueError as exc:
        # The decoder's error carries the whole document; keep only the position.
        line = getattr(exc, "lineno", "?")
        raise SettingsError(f"{path}: not valid JSON (line {line})") from None
    if not isinstance(data, Mapping):
        raise SettingsError(f"{path}: settings must be a JSON object")
    return Settings(path, data)


def key_variable(provider: str) -> str:
    """The environment variable checked for a provider: ``OPENROUTER_API_KEY``."""
    return re.sub(r"[^A-Za-z0-9]+", "_", provider).strip("_").upper() + "_API_KEY"


def _locate(provider, value, path, environ):
    """The key and a description of where it came from, or ``(None, reason)``."""
    environ = os.environ if environ is None else environ
    if value:
        return value, "the value passed by the caller"
    variable = key_variable(provider)
    settings = load_settings(path, environ=environ)
    entry = settings.provider(provider)
    where = f"providers.{provider}"
    named = entry.get("api_key_env")
    if named is not None and (not isinstance(named, str) or not named):
        raise SettingsError(f"{settings.path}: {where}.api_key_env must name a variable")
    if named and environ.get(named):
        return environ[named], f"environment variable {named} ({where}.api_key_env)"
    key = entry.get("api_key")
    if key is not None and not isinstance(key, str):
        raise SettingsError(f"{settings.path}: {where}.api_key must be a string")
    if key:
        if not settings.private:
            raise SettingsError(
                f"{settings.path} holds a key and can be read by other users; "
                f"run: chmod 600 {settings.path}"
            )
        return key, f"{where}.api_key in {settings.path}"
    if environ.get(variable):
        return environ[variable], f"environment variable {variable}"
    target = settings.path or f"{SETTINGS_DIRECTORY}/{SETTINGS_FILE}"
    places = [f"add {where}.api_key to {target}"]
    if named:
        places.append(f"set {named}")
    places.append(f"set {variable}")
    return None, f"No API key for provider {provider!r}: " + ", or ".join(places)


def api_key(
    provider: str,
    *,
    value: str | None = None,
    path: Path | None = None,
    environ: Mapping | None = None,
) -> str:
    """The key of ``provider``, by the order in the module description."""
    key, source = _locate(provider, value, path, environ)
    if key is None:
        raise SettingsError(source)
    return key


@dataclass(frozen=True)
class Connection:
    """What a client needs to reach a provider. Its text form shows no secret."""

    provider: str
    api_key: str = field(repr=False)
    base_url: str | None = None
    # Routing headers of a gateway; they can identify an account, so they are hidden too.
    headers: Mapping = field(default_factory=dict, repr=False)


def connection(
    provider: str,
    *,
    value: str | None = None,
    path: Path | None = None,
    environ: Mapping | None = None,
) -> Connection:
    """The key of ``provider`` with the ``base_url`` and ``extra_headers`` of its entry."""
    key = api_key(provider, value=value, path=path, environ=environ)
    try:
        settings = load_settings(path, environ=environ)
    except SettingsError:
        if not value:
            raise
        settings = Settings()  # The caller's key needs no file.
    entry, where = settings.provider(provider), f"{settings.path}: providers.{provider}"
    base_url, headers = entry.get("base_url"), entry.get("extra_headers", {})
    if base_url is not None and (not isinstance(base_url, str) or not base_url):
        raise SettingsError(f"{where}.base_url must be a URL")
    if not isinstance(headers, Mapping) or not all(
        isinstance(name, str) and isinstance(text, str) for name, text in headers.items()
    ):
        raise SettingsError(f"{where}.extra_headers must map header names to strings")
    return Connection(provider, key, base_url, dict(headers))


def key_source(
    provider: str, *, path: Path | None = None, environ: Mapping | None = None
) -> str | None:
    """Where the key of ``provider`` would come from, or None. Never the key."""
    key, source = _locate(provider, None, path, environ)
    return source if key is not None else None


def main(arguments=None) -> int:
    """Report, per provider, where its key comes from. Prints no key."""
    names = list(sys.argv[1:] if arguments is None else arguments)
    try:
        settings = load_settings()
        print(f"settings file: {settings.path or 'none found'}")
        missing = 0
        for name in names or sorted(settings.providers):
            source = key_source(name)
            missing += source is None
            print(f"{name}: {'key from ' + source if source else 'no key'}")
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
