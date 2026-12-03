"""Native τ² environment plus three read-only checks used by the paper's plans."""

from datetime import datetime

from tau2.domains.airline.data_model import FlightDB, FlightInfo
from tau2.domains.airline.tools import AirlineTools
from tau2.environment.environment import Environment
from tau2.environment.toolkit import ToolType, is_tool

from .catalog import WRITES


class AirlineChecks(AirlineTools):
    @is_tool(ToolType.READ)
    def check_no_flown(self, flights: list[FlightInfo]) -> bool:
        """Check dated flight segments. True only when every segment is unflown."""
        rows = [FlightInfo(**item) if isinstance(item, dict) else item for item in flights]
        return bool(rows) and all(
            self.get_flight_status(item.flight_number, item.date)
            in ("available", "on time", "delayed", "cancelled")
            for item in rows
        )

    @is_tool(ToolType.READ)
    def check_no_cancelled(self, flights: list[FlightInfo]) -> bool:
        """True if none of the dated flight segments was cancelled by the airline."""
        rows = [FlightInfo(**item) if isinstance(item, dict) else item for item in flights]
        if not rows:
            raise ValueError("Provide at least one flight")
        return all(
            self.get_flight_status(item.flight_number, item.date) != "cancelled" for item in rows
        )

    @is_tool(ToolType.READ)
    def hours_difference(self, date_from: str, date_to: str) -> float:
        """Return elapsed hours; normalized Soteria observations use exact seconds."""
        return (
            datetime.fromisoformat(date_to) - datetime.fromisoformat(date_from)
        ).total_seconds() / 3600


class RecordedEnvironment(Environment):
    def __init__(self, *, save, writes=WRITES, **kwargs):
        super().__init__(**kwargs)
        self.save = save
        self.writes = writes

    def set_state(self, *args, **kwargs):
        super().set_state(*args, **kwargs)
        self.save("initial_database", self.tools.db.model_dump(mode="json"))

    def get_response(self, message):
        self.save("native_call", message.model_dump(mode="json"))
        response = super().get_response(message)
        self.save("native_reply", response.model_dump(mode="json"))
        if message.name in self.writes:
            self.save(
                "database_after_write",
                dict(after_call=message.id, database=self.tools.db.model_dump(mode="json")),
            )
        return response


def environment(data_dir, *, save=None, domain_name="airline", solo_mode=False):
    if solo_mode:
        raise ValueError("Airline has no solo mode")
    cls = RecordedEnvironment if save is not None else Environment
    return cls(
        **({"save": save} if save is not None else {}),
        domain_name=domain_name,
        policy=(data_dir / "policy.md").read_text(),
        tools=AirlineChecks(FlightDB.load(data_dir / "db.json")),
    )
