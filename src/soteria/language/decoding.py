"""Strict structural helpers for versioned, data-only encodings."""

from soteria.language.values import FrozenMap


def record(value, fields, label):
    if not isinstance(value, FrozenMap) or set(value) != set(fields.split()):
        raise ValueError(f"Invalid {label} fields")
    return value


def sequence(value, label):
    if type(value) is not tuple:
        raise ValueError(f"{label} must be a sequence")
    return value
