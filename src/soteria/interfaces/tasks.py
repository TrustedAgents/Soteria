"""Task categories select requirements and reusable plans without owning tools."""

from dataclasses import dataclass, field

from soteria.language.names import require_id, require_name
from soteria.language.types import RecordType, type_data
from soteria.language.values import Value, freeze


@dataclass(frozen=True, slots=True)
class TaskType:
    id: str
    required_policy_sets: tuple[str, ...] = ()
    relevant_plans: tuple[str, ...] = ()
    context: RecordType = field(default_factory=RecordType)
    description: str = ""
    version: str = "1"

    def __post_init__(self) -> None:
        require_id(self.id)
        require_name(self.version)
        if not isinstance(self.context, RecordType):
            raise TypeError("Task context must have a record schema")
        if type(self.description) is not str:
            raise TypeError("Task description must be a string")
        for attr in ("required_policy_sets", "relevant_plans"):
            supplied = getattr(self, attr)
            if type(supplied) not in (tuple, list):
                raise TypeError(f"{attr} must be a sequence of IDs")
            for identifier in supplied:
                require_id(identifier)
            object.__setattr__(self, attr, tuple(sorted(set(supplied))))


def task_data(task: TaskType) -> Value:
    return freeze(
        {
            "id": task.id,
            "version": task.version,
            "description": task.description,
            "context": type_data(task.context),
            "required_policy_sets": task.required_policy_sets,
            "relevant_plans": task.relevant_plans,
        }
    )
