"""Budgeted retrieval of immutable evidence fields and explicit collection pages."""

from dataclasses import dataclass

from soteria.guidance.rendering import BudgetExceeded, TokenBudget
from soteria.language.values import FrozenMap, Value, dumps, freeze


@dataclass(frozen=True, slots=True)
class RetrievedValue:
    data: FrozenMap
    tokens: int

    @property
    def text(self) -> str:
        return dumps(self.data)


def retrieve_value(
    reference: str,
    value: Value,
    budget: TokenBudget,
    *,
    path: tuple[str | int, ...] = (),
    offset: int | None = None,
    limit: int | None = None,
) -> RetrievedValue:
    value = freeze(value)
    path = tuple(path)
    for component in path:
        if isinstance(value, FrozenMap) and type(component) is str:
            value = value[component]
        elif type(value) is tuple and type(component) is int and 0 <= component < len(value):
            value = value[component]
        else:
            raise ValueError(
                "Evidence path does not select an existing record field or sequence item"
            )
    kind = "record" if isinstance(value, FrozenMap) else type(value).__name__
    collection = isinstance(value, FrozenMap) or type(value) in (tuple, str)
    total = len(value) if collection else None
    metadata = {"ref": reference, "path": path}
    if offset is not None or limit is not None:
        offset = 0 if offset is None else offset
        if not collection or type(offset) is not int or offset < 0 or offset > total:
            raise ValueError("Evidence page offset is outside a collection")
        if type(limit) is not int or limit < 1:
            raise ValueError("Evidence pages need a positive limit")
        end = min(offset + limit, total)
        value = (
            FrozenMap(value.entries[offset:end])
            if isinstance(value, FrozenMap)
            else value[offset:end]
        )
        metadata.update(
            {
                "offset": offset,
                "end": end,
                "total": total,
                "next_offset": end if end < total else None,
            }
        )
        complete = offset == 0 and end == total
    else:
        complete = True
    payload = freeze({**metadata, "value": value, "complete": complete, "needs_expansion": False})
    cost = budget.tokens(dumps(payload))
    if cost <= budget.maximum:
        return RetrievedValue(payload, cost)
    summary = freeze(
        {
            "ref": reference,
            "path": path,
            "type": kind,
            "size": total,
            "requested_offset": offset,
            "requested_limit": limit,
            "needs_expansion": True,
        }
    )
    cost = budget.tokens(dumps(summary))
    if cost > budget.maximum:
        raise BudgetExceeded(cost)
    return RetrievedValue(summary, cost)
