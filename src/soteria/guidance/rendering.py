"""Budgeted snapshots and exact deltas with explicit expansion requirements."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from soteria.language.values import FrozenMap, dumps, freeze, value_equal


def estimate_tokens(text: str) -> int:
    """Documented estimate, not model usage: ceil(UTF-8 byte length / 4)."""
    return (len(text.encode("utf-8")) + 3) // 4


@dataclass(frozen=True, slots=True)
class TokenBudget:
    maximum: int = 1024
    count: Callable[[str], int] = estimate_tokens

    def __post_init__(self):
        if type(self.maximum) is not int or self.maximum < 1 or not callable(self.count):
            raise ValueError("A token budget needs a positive maximum and a counting function")

    def tokens(self, text: str) -> int:
        result = self.count(text)
        if type(result) is not int or result < 0:
            raise ValueError("Token counter must return a nonnegative integer")
        return result


class BudgetExceeded(ValueError):
    def __init__(self, minimum: int):
        self.minimum = minimum
        super().__init__(f"The minimum guidance envelope requires {minimum} counted tokens")


@dataclass(frozen=True, slots=True)
class Guidance:
    cursor: str
    data: FrozenMap
    tokens: int

    @property
    def text(self) -> str:
        return dumps(self.data)


class GuidanceRenderer:
    def __init__(self, namespace: str, *, history_limit: int = 8):
        if type(history_limit) is not int or history_limit < 1:
            raise ValueError("Guidance history limit must be positive")
        self.namespace = namespace
        self.history_limit = history_limit
        self._counter = 0
        self._history: OrderedDict[str, FrozenMap] = OrderedDict()

    def state_for(self, cursor: str | None) -> str | None:
        view = self._history.get(cursor)
        return None if view is None else view["state"]

    def render(self, full: FrozenMap, budget: TokenBudget, cursor: str | None = None) -> Guidance:
        """Return the most informative fitting layout; never trim semantic state.

        ``full`` contains the authoritative state ID and current actions. Compact
        layouts explicitly reference omitted details. A delta patches the exact
        view emitted for its base cursor, including any references in that view.
        """
        full = freeze(full)
        actions = full["actions"]
        compact_actions = tuple(
            freeze(
                {
                    **{key: value for key, value in action.items() if key != "arguments"},
                    "arguments_ref": action["id"],
                }
            )
            for action in actions
        )
        compact = freeze(
            {
                **dict(full),
                "actions": compact_actions,
                "needs_expansion": True,
                "details_ref": "snapshot",
            }
        )
        if "residual" in full:
            compact = freeze(
                {
                    **{
                        key: value
                        for key, value in compact.items()
                        if key not in ("residual", "remaining")
                    },
                    "residual_ref": "residual",
                    "remaining_ref": "remaining",
                    "future_states": len(full["residual"]["nodes"]),
                }
            )
        minimal = freeze(
            {
                key: full[key]
                for key in (
                    "state",
                    "coverage",
                    "pending",
                    "finish_allowed",
                    "halted",
                    "proof_applicable",
                )
                if key in full
            }
        )
        minimal = freeze(
            {
                **dict(minimal),
                "action_count": len(actions),
                "actions_ref": "actions",
                "details_ref": "snapshot",
                "needs_expansion": True,
            }
        )
        minimum = None
        for view in (full, compact, minimal):
            identifier = next(
                (key for key, previous in self._history.items() if previous == view),
                f"{self.namespace}:g{self._counter + 1}",
            )
            messages = [freeze({"kind": "snapshot", "cursor": identifier, "view": view})]
            if cursor in self._history:
                base = self._history[cursor]
                messages.append(
                    freeze(
                        {
                            "kind": "delta",
                            "cursor": identifier,
                            "base": cursor,
                            "set": {
                                key: value
                                for key, value in view.items()
                                if key not in base or not value_equal(base[key], value)
                            },
                            "remove": tuple(key for key in base if key not in view),
                        }
                    )
                )
            measured = tuple((budget.tokens(dumps(message)), message) for message in messages)
            cost, message = min(measured, key=lambda item: item[0])
            minimum = cost if minimum is None else min(minimum, cost)
            if cost <= budget.maximum:
                if identifier not in self._history:
                    self._counter += 1
                    self._history[identifier] = view
                self._history.move_to_end(identifier)
                while len(self._history) > self.history_limit:
                    self._history.popitem(last=False)
                return Guidance(identifier, message, cost)
        raise BudgetExceeded(minimum)


def apply_guidance(
    previous: FrozenMap | None, guidance: Guidance, cursor: str | None = None
) -> FrozenMap:
    """Host utility for applying snapshots/deltas; mismatched bases are explicit."""
    data = guidance.data
    if data["kind"] == "snapshot":
        return data["view"]
    if previous is None or data["base"] != cursor:
        raise ValueError("Guidance delta does not match the host's base cursor")
    return freeze(
        {
            **{key: value for key, value in previous.items() if key not in data["remove"]},
            **dict(data["set"]),
        }
    )
