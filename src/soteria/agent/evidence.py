"""Read-only comparisons over recorded JSON results for planner decisions."""

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from soteria.language.values import FrozenMap, freeze
from soteria.runtime.events import OutcomeStatus

RANK_INSTRUCTIONS = """To compare options by a numeric criterion, use a local evidence query:
{"rank":{"sources":[{"event":1,"path":["options"],"by":["amount"]}],"limit":3}}
Events are numbered from 1. Each path selects a list within a successful tool result. Use [] for a result that is itself a list. For each item, by selects its numeric score. A "*" array step sums the selected numbers across members, e.g. ["parts","*","amount"]. Combine sources with different shapes by giving each its own path and by. Supply sources from the relevant observations once each. Check any other constraints against the records. All supplied items are ranked together, ascending by default. Optional descending, offset and limit (1 to 10) control the page. Rows identify the original event and item path. An omitted value can be retrieved from the original result."""


def _shape(value):
    """What a value holds, without its contents: a record's fields, a list's length."""
    if isinstance(value, dict):
        return f"a record with fields {sorted(value)[:20]}"
    if isinstance(value, list):
        if value and isinstance(value[0], dict):
            return f"a list of {len(value)} records with fields {sorted(value[0])[:20]}"
        return f"a list of {len(value)}"
    return f"a single {type(value).__name__}"


def _at(value, path):
    for part in path:
        if isinstance(value, dict) and type(part) is str and part in value:
            value = value[part]
        elif isinstance(value, list) and type(part) is int and 0 <= part < len(value):
            value = value[part]
        else:
            # Say what is there, so a wrong step can be corrected in one try.
            raise ValueError(
                f"Missing evidence path {list(path)!r} at {part!r}: that place is {_shape(value)}"
            )
    return value


def _number(value):
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        # Rank the decimal quantities in JSON exactly, including ties between a sum
        # and a directly quoted value. Only the displayed score may be rounded.
        return Fraction(str(value))
    raise ValueError("Ranking requires a finite numeric field on every item")


def _score(item, by):
    if "*" not in by:
        return _number(_at(item, by))
    star = by.index("*")
    members = _at(item, by[:star])
    if not isinstance(members, list):
        raise ValueError("The * score step requires an array")
    return sum(_number(_at(member, by[star + 1 :])) for member in members)


@dataclass(frozen=True, slots=True)
class RankEvidence:
    """A planner selects observations and scores. The host supplies the result resolver."""

    sources: tuple[FrozenMap, ...]
    offset: int = 0
    limit: int = 5
    descending: bool = False

    def __post_init__(self):
        sources = freeze(self.sources)
        if type(sources) is not tuple or not 1 <= len(sources) <= 16:
            raise ValueError("Ranking needs between 1 and 16 sources")
        seen = set()
        for source in sources:
            if not isinstance(source, FrozenMap) or set(source) != {"event", "path", "by"}:
                raise ValueError("Each rank source needs event, path and by")
            if type(source["event"]) is not int or source["event"] < 1:
                raise ValueError("Unknown evidence event")
            for key in ("path", "by"):
                path = source[key]
                if type(path) is not tuple or any(
                    type(p) is not str and (type(p) is not int or p < 0) for p in path
                ):
                    raise ValueError("Evidence paths contain field names or nonnegative indices")
            if source["by"].count("*") > 1:
                raise ValueError("A score path supports one array sum")
            reference = (source["event"], source["path"])
            if reference in seen:
                raise ValueError("Duplicate ranking source")
            seen.add(reference)
        if type(self.limit) is not int or not 1 <= self.limit <= 10:
            raise ValueError("Ranking page limit must be 1 to 10")
        if type(self.offset) is not int or self.offset < 0 or type(self.descending) is not bool:
            raise ValueError("Invalid ranking offset or direction")
        object.__setattr__(self, "sources", sources)

    def evaluate(self, result_for_event):
        ranked = []
        for source in self.sources:
            number, path, by = source["event"], source["path"], source["by"]
            items = _at(result_for_event(number), path)
            if not isinstance(items, list):
                raise ValueError("Each rank source must select an array")
            for index, item in enumerate(items):
                try:
                    score = _score(item, by)
                except ValueError as exc:
                    raise ValueError(f"Event {number}, item {index}: {exc}") from exc
                ranked.append((score, number, path, index, item))
        ranked.sort(key=lambda row: row[0], reverse=self.descending)
        end = self.offset + self.limit
        page = []
        for score, number, path, index, item in ranked[self.offset : end]:
            if isinstance(score, Fraction):
                try:
                    score = int(score) if score.denominator == 1 else float(score)
                except OverflowError as exc:
                    raise ValueError(
                        f"Event {number}, item {index}: score exceeds numeric range"
                    ) from exc
            row = {"score": score, "event": number, "path": [*path, index]}
            if len(json.dumps(item, separators=(",", ":"))) <= 1000:
                row["value"] = item
            else:
                row["retrieve_required"] = True
            page.append(row)
        return {
            "rows": page,
            "total": len(ranked),
            "next_offset": end if end < len(ranked) else None,
        }


@dataclass(frozen=True, slots=True)
class RecordReference:
    """Values at ``path`` in a result of ``source`` name records ``tool`` reads by ``argument``.

    The application declares these links, as a schema declares a foreign key: a
    parent record's list of child identifiers names the children that a lookup
    tool reads by its identifier argument. A ``"*"`` step of ``path`` selects
    every item of a list.
    """

    source: str
    path: tuple[str, ...]
    tool: str
    argument: str

    def __post_init__(self):
        object.__setattr__(self, "path", tuple(self.path))
        for name in (self.source, self.tool, self.argument, *self.path):
            if type(name) is not str or not name:
                raise ValueError("A record reference names its tools, argument and path")


def _named(value, path):
    """The values at ``path``, with ``"*"`` taking every item of a list; absent paths name none."""
    if not path:
        return [value]
    step, rest = path[0], path[1:]
    if step == "*":
        if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence):
            return []
        return [found for item in value for found in _named(item, rest)]
    if isinstance(value, Mapping) and step in value:
        return _named(value[step], rest)
    return []


def _identifier(value):
    # Text and integers identify records; a truth value is not an integer here.
    return (type(value) is str and value != "") or type(value) is int


def unread_records(history, references, *, largest=20):
    """Records that recorded results name and no successful call has read, in order named.

    ``history`` is a session's recorded calls (``Session.history``). Each entry
    is the read that would fetch a record and the index of the event whose
    result named it. Only text and integer identifiers count. At most
    ``largest`` entries are returned, with ``more`` set when others exist.
    Nothing here calls a tool.
    """
    succeeded = [event for event in history if event.outcome.status is OutcomeStatus.SUCCESS]
    read = {
        (event.request.tool, name, value)
        for event in succeeded
        for name, value in event.request.arguments.items()
        if _identifier(value)
    }
    unread, seen = [], set()
    for event in succeeded:
        for reference in references:
            if reference.source != event.request.tool:
                continue
            for value in _named(event.outcome.result, reference.path):
                key = (reference.tool, reference.argument, value)
                if not _identifier(value) or key in read or key in seen:
                    continue
                seen.add(key)
                unread.append(
                    {
                        "tool": reference.tool,
                        "arguments": {reference.argument: value},
                        "named_in_event": event.index,
                    }
                )
    listing = {"records": unread[:largest]}
    if len(unread) > largest:
        listing["more"] = len(unread) - largest
    return listing
