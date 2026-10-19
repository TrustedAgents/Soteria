"""Focused immutable edits; a patched plan still requires complete verification."""

from dataclasses import dataclass, replace

from soteria.language.names import require_name
from soteria.language.plan_encoding import plan_data
from soteria.language.plans import PlanDefinition, State
from soteria.language.values import fingerprint, freeze


@dataclass(frozen=True, slots=True)
class PlanPatch:
    base_fingerprint: str
    states: tuple[State, ...]

    def __post_init__(self):
        require_name(self.base_fingerprint)
        states = tuple(self.states)
        if not states or any(not isinstance(state, State) for state in states):
            raise TypeError("A patch needs replacement State definitions")
        if len({state.id for state in states}) != len(states):
            raise ValueError("Duplicate replacement state")
        object.__setattr__(self, "states", states)

    def apply(self, plan: PlanDefinition) -> PlanDefinition:
        if fingerprint(plan_data(plan)) != self.base_fingerprint:
            raise ValueError("Patch targets a different plan revision")
        replacements = {state.id: state for state in self.states}
        if not replacements.keys() <= {state.id for state in plan.states}:
            raise ValueError("A focused patch may replace only existing states")
        # Graph/type checking and every proof obligation remain the admission path's job.
        return replace(
            plan,
            states=tuple(replacements.get(state.id, state) for state in plan.states),
            source_map=freeze(
                {name: span for name, span in plan.source_map.items() if name not in replacements}
            ),
        )
