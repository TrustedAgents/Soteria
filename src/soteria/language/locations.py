"""Validate optional source spans without reading or executing source files."""

from soteria.language.decoding import record
from soteria.language.values import FrozenMap, freeze_evidence


def source_locations(value, state_ids):
    value = freeze_evidence(value)
    if not isinstance(value, FrozenMap) or not value.keys() <= state_ids:
        raise ValueError("Source locations must name declared plan states")
    for location in value.values():
        record(location, "file line column end_line end_column", "source span")
        if type(location["file"]) is not str:
            raise TypeError("Source filename must be text")
        if any(
            type(location[key]) is not int or location[key] < 1
            for key in ("line", "column", "end_line", "end_column")
        ):
            raise ValueError("Source line and column positions must be positive integers")
        if (location["end_line"], location["end_column"]) < (location["line"], location["column"]):
            raise ValueError("Source span ends before it begins")
    return value
