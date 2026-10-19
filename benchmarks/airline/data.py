"""Load original task data without exposing evaluation answers to the agent."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

TASK_IDS = ("1", "41", "42")


@dataclass(frozen=True)
class TaskCase:
    id: str
    user_id: str
    brief: str
    expected_cancellations: tuple[str, ...]
    required_inspections: tuple[str, ...]
    original: dict

    @property
    def context(self):
        return {"user_id": self.user_id, "brief": self.brief}


def load_cases(data_dir):
    data_dir = Path(data_dir)
    tasks = json.loads((data_dir / "tasks.json").read_text())
    selected = {task["id"]: task for task in tasks if task["id"] in TASK_IDS}
    if set(selected) != set(TASK_IDS):
        raise ValueError("The fixed task subset is missing from this dataset")
    cases = []
    for identifier in TASK_IDS:
        task = selected[identifier]
        if task["initial_state"] is not None:
            raise ValueError("This port does not support task-specific initial-state overrides")
        user = task["user_scenario"]["instructions"]
        match = re.search(r"Your user id is ([a-z0-9_]+)\.", user["known_info"])
        if match is None:
            raise ValueError("Task must supply its own user identity")
        actions = task["evaluation_criteria"]["actions"]
        if any(
            action["name"]
            not in ("get_user_details", "get_reservation_details", "cancel_reservation")
            for action in actions
        ):
            raise ValueError("Task requires actions outside this cancellation port")
        brief = "\n\n".join(
            user[key]
            for key in ("known_info", "reason_for_call", "task_instructions", "unknown_info")
            if user.get(key)
        )
        cases.append(
            TaskCase(
                identifier,
                match[1],
                brief,
                tuple(
                    action["arguments"]["reservation_id"]
                    for action in actions
                    if action["name"] == "cancel_reservation"
                ),
                tuple(
                    action["arguments"]["reservation_id"]
                    for action in actions
                    if action["name"] == "get_reservation_details"
                ),
                task,
            )
        )
    return tuple(cases)


def source_manifest(data_dir):
    return {
        name: hashlib.sha256((Path(data_dir) / name).read_bytes()).hexdigest()
        for name in ("tasks.json", "db.json", "policy.md")
    }
