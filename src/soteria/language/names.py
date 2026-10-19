"""Validation for stable public identifiers."""

import re


def require_id(identifier: str) -> None:
    if type(identifier) is not str or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+", identifier
    ):
        raise ValueError(f"Expected a namespaced identifier: {identifier!r}")


def require_name(name: str) -> None:
    if type(name) is not str or not name:
        raise ValueError("Name must be a nonempty string")
