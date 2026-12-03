"""Provider-independent structured decisions and bounded agent observations."""

from dataclasses import dataclass, field
from typing import Protocol

from soteria.agent.evidence import RankEvidence
from soteria.guidance.rendering import Guidance, TokenBudget
from soteria.guidance.retrieval import RetrievedValue
from soteria.language.names import require_id, require_name
from soteria.language.plans import PlanDefinition
from soteria.language.values import FrozenMap, Value, dumps, freeze
from soteria.planning import PlanPatch
from soteria.runtime.events import Alignment
from soteria.telemetry import TokenUsage


@dataclass(frozen=True, slots=True)
class SelectAction:
    action_id: str

    def __post_init__(self):
        require_name(self.action_id)


@dataclass(frozen=True, slots=True)
class SubmitDecision:
    action_id: str
    result: Value

    def __post_init__(self):
        require_name(self.action_id)
        object.__setattr__(self, "result", freeze(self.result))


@dataclass(frozen=True, slots=True)
class ProposeCall:
    tool: str
    arguments: FrozenMap
    alignment: Alignment = Alignment.AUTO

    def __post_init__(self):
        require_id(self.tool)
        arguments = freeze(self.arguments)
        if not isinstance(arguments, FrozenMap):
            raise TypeError("Proposed arguments must form a record")
        if not isinstance(self.alignment, Alignment):
            raise TypeError("Alignment intent must be explicit")
        object.__setattr__(self, "arguments", arguments)


@dataclass(frozen=True, slots=True)
class Retrieve:
    reference: str
    path: tuple[str | int, ...] = ()
    offset: int | None = None
    limit: int | None = None

    def __post_init__(self):
        require_name(self.reference)
        path = tuple(self.path)
        if any(type(part) not in (str, int) for part in path):
            raise TypeError("Retrieval paths contain record names or sequence indices")
        object.__setattr__(self, "path", path)


@dataclass(frozen=True, slots=True)
class Replan:
    plan: PlanDefinition
    bindings: FrozenMap = FrozenMap()

    def __post_init__(self):
        if not isinstance(self.plan, PlanDefinition):
            raise TypeError("Replanning requires a typed plan")
        bindings = freeze(self.bindings)
        if not isinstance(bindings, FrozenMap):
            raise TypeError("Plan bindings must form a record")
        object.__setattr__(self, "bindings", bindings)


@dataclass(frozen=True, slots=True)
class SelectPlan:
    plan_id: str
    bindings: FrozenMap = FrozenMap()

    def __post_init__(self):
        require_id(self.plan_id)
        bindings = freeze(self.bindings)
        if not isinstance(bindings, FrozenMap):
            raise TypeError("Plan bindings must form a record")
        object.__setattr__(self, "bindings", bindings)


@dataclass(frozen=True, slots=True)
class RepairPlan:
    patch: PlanPatch

    def __post_init__(self):
        if not isinstance(self.patch, PlanPatch):
            raise TypeError("Focused repair requires a PlanPatch")


@dataclass(frozen=True, slots=True)
class Finish:
    pass


type Decision = (
    SelectAction
    | SubmitDecision
    | ProposeCall
    | Retrieve
    | RankEvidence
    | Replan
    | SelectPlan
    | RepairPlan
    | Finish
)


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    decision: Decision
    usage: TokenUsage | None = None

    def __post_init__(self):
        if not isinstance(
            self.decision,
            (
                SelectAction,
                SubmitDecision,
                ProposeCall,
                Retrieve,
                RankEvidence,
                Replan,
                SelectPlan,
                RepairPlan,
                Finish,
            ),
        ):
            raise TypeError("A provider must return a supported structured decision")
        if self.usage is not None and not isinstance(self.usage, TokenUsage):
            raise TypeError("Provider usage must be TokenUsage or explicitly unavailable")


@dataclass(frozen=True, slots=True)
class AgentObservation:
    task_type: str
    guidance: Guidance
    view: FrozenMap  # Reconstructed current rendered view for programmatic policies.
    feedback: RetrievedValue | None = None
    remaining_model_tokens: int | None = None  # Adapter uses this to bound its request.

    @property
    def prompt(self) -> str:
        """Wire payload carries the delta, not another full copy of the view.

        A model adapter retains its conversation/base state and supplies its own
        system instructions. Provider usage must include those instructions and
        any conversation material it sends, not just this payload's length.
        """
        return dumps(
            freeze(
                {
                    "task_type": self.task_type,
                    "task_ref": "task",
                    "guidance": self.guidance.data,
                    "feedback": None if self.feedback is None else self.feedback.data,
                }
            )
        )


class DecisionProvider(Protocol):
    def decide(self, observation: AgentObservation) -> DecisionResponse: ...


class ModelResponseError(Exception):
    """A received response could not produce a decision; preserve its usage."""

    def __init__(self, message: str, usage: TokenUsage | None = None):
        if usage is not None and not isinstance(usage, TokenUsage):
            raise TypeError("Response error usage must be TokenUsage or unavailable")
        super().__init__(message)
        self.usage = usage


@dataclass(frozen=True, slots=True)
class AgentLimits:
    turns: int = 32
    replans: int = 3
    retrievals: int = 16
    blocked_calls: int = 3
    model_tokens: int | None = 50000
    guidance: TokenBudget = field(default_factory=lambda: TokenBudget(1024))
    retrieval: TokenBudget = field(default_factory=lambda: TokenBudget(1024))
    feedback: TokenBudget = field(default_factory=lambda: TokenBudget(512))
    blocked_decisions: int = 3

    def __post_init__(self):
        for name in ("turns", "replans", "retrievals", "blocked_calls", "blocked_decisions"):
            value = getattr(self, name)
            minimum = 0 if name in ("replans", "retrievals") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"Agent {name} limit must be an integer >= {minimum}")
        if self.model_tokens is not None and (
            type(self.model_tokens) is not int or self.model_tokens < 1
        ):
            raise ValueError("Model token limit must be positive or explicitly disabled")
        for name in ("guidance", "retrieval", "feedback"):
            if not isinstance(getattr(self, name), TokenBudget):
                raise TypeError(f"Agent {name} budget must be a TokenBudget")
