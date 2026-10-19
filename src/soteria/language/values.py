"""Immutable JSON-shaped evidence with type-sensitive equality.

No mutable tool result is retained. In particular, Python's ``True == 1`` must
not make differently typed tool arguments or configurations match.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass


class UnsupportedValue(ValueError):
    """A value cannot be represented by the supported language."""


@dataclass(frozen=True, slots=True, eq=False)
class FrozenMap(Mapping[str, "Value"]):
    entries: tuple[tuple[str, Value], ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if any(type(key) is not str for key, _ in entries):
            raise UnsupportedValue("Record keys must be strings")
        if len({key for key, _ in entries}) != len(entries):
            raise UnsupportedValue("Duplicate record key")
        object.__setattr__(
            self, "entries", tuple(sorted((key, freeze(value)) for key, value in entries))
        )

    def __getitem__(self, key: str) -> Value:
        for name, value in self.entries:
            if name == key:
                return value
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (key for key, _ in self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FrozenMap) and value_key(self) == value_key(other)

    def __hash__(self) -> int:
        return hash(value_key(self))


type Value = None | bool | int | str | tuple[Value, ...] | FrozenMap


def freeze(value: object) -> Value:
    """Copy external values into the supported, deeply immutable representation."""
    return _freeze(value, set())


def _freeze(value: object, active: set[int]) -> Value:
    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, FrozenMap):
        return value
    if isinstance(value, Mapping) or type(value) in (tuple, list):
        if id(value) in active:
            raise UnsupportedValue("Cyclic values are not supported")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                return FrozenMap(tuple((key, _freeze(item, active)) for key, item in value.items()))
            return tuple(_freeze(item, active) for item in value)
        finally:
            active.remove(id(value))
    raise UnsupportedValue(f"Unsupported value type: {type(value).__name__}")


def thaw(value: Value) -> object:
    """Return a fresh JSON-shaped copy for a tool or serializer."""
    if isinstance(value, FrozenMap):
        return {key: thaw(item) for key, item in value.entries}
    if type(value) is tuple:
        return [thaw(item) for item in value]
    return value


def value_key(value: Value) -> tuple:
    """A recursively typed identity suitable for matching and deduplication."""
    if isinstance(value, FrozenMap):
        return ("record", tuple((key, value_key(item)) for key, item in value.entries))
    if type(value) is tuple:
        return ("sequence", tuple(value_key(item) for item in value))
    if value is None or type(value) in (bool, int, str):
        return (type(value).__name__, value)
    raise UnsupportedValue(f"Not a frozen value: {type(value).__name__}")


def value_equal(left: Value, right: Value) -> bool:
    return value_key(left) == value_key(right)


def dumps(value: Value) -> str:
    value_key(value)  # Reject values outside the canonical representation.
    return json.dumps(thaw(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def loads(source: str) -> Value:
    def record(pairs: list[tuple[str, object]]) -> FrozenMap:
        return FrozenMap(tuple(pairs))

    return freeze(json.loads(source, object_pairs_hook=record))


def fingerprint(value: Value) -> str:
    return hashlib.sha256(dumps(value).encode("utf-8")).hexdigest()


def freeze_evidence(value: object) -> Value:
    """Check external payloads can be recorded before any dispatch or callback.

    Leave room for event/checkpoint envelopes within the serializer's nesting
    limit. Python may also impose an integer-to-decimal conversion limit; it is
    an explicit unsupported payload, never an exception after external effects.
    """
    try:
        frozen = freeze(value)
        pending = [(frozen, 0)]
        while pending:
            item, depth = pending.pop()
            if depth > 128:
                raise UnsupportedValue("Evidence nesting exceeds the supported depth of 128")
            if isinstance(item, FrozenMap):
                pending.extend((child, depth + 1) for _, child in item.entries)
            elif type(item) is tuple:
                pending.extend((child, depth + 1) for child in item)
        dumps(frozen)
        return frozen
    except UnsupportedValue:
        raise
    except (ValueError, RecursionError) as exc:
        raise UnsupportedValue(f"Evidence cannot be canonically serialized: {exc}") from exc
