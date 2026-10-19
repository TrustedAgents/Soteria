"""Independent cancellation checks over the actual trace and original database."""

import json
from datetime import datetime

from soteria.runtime.events import OutcomeStatus

from .tools import CANCEL, CONFIRM, ELIGIBLE


def audit_cancellations(history, initial, user_id):
    return audit_cancellation_data(history, initial.model_dump(), user_id)


def audit_cancellation_data(history, initial, user_id):
    """Audit saved JSON facts without loading or executing the native environment."""
    issues, cancelled = [], set()
    last_write = -1
    for position, event in enumerate(history):
        if event.request.tool != CANCEL.id:
            continue
        identifier = event.request.arguments["reservation_id"]
        row = initial["reservations"].get(identifier)
        if row is not None:
            # FlightDB adds this default when loading the original JSON dataset.
            row = {"status": None, **row}
        if row is None or row["user_id"] != user_id:
            issues.append(f"{position}: cancellation does not belong to the task user")
        if row is not None:
            age = datetime(2024, 5, 15, 15) - datetime.fromisoformat(row["created_at"])
            statuses = [
                initial["flights"][segment["flight_number"]]["dates"][segment["date"]]["status"]
                for segment in row["flights"]
            ]
            unflown = bool(statuses) and not (
                set(statuses) - {"available", "on time", "delayed", "cancelled"}
            )
            refundable = (
                0 <= age.total_seconds() <= 86400
                or row["cabin"] == "business"
                or "cancelled" in statuses
            )
            # These three user briefs supply no covered insurance reason.
            if (
                not unflown
                or not refundable
                or row["status"] is not None
                or identifier in cancelled
            ):
                issues.append(f"{position}: original booking facts do not permit cancellation")
        recent = history[last_write + 1 : position]
        witnessed = any(
            prior.request.tool == ELIGIBLE.id
            and prior.request.arguments["reservation_id"] == identifier
            and prior.outcome.status == OutcomeStatus.SUCCESS
            and prior.outcome.result["eligible"] is True
            for prior in recent
        )
        if not witnessed:
            issues.append(f"{position}: no fresh eligibility observation")
        confirmed = False
        for prior in recent:
            if (
                prior.request.tool != CONFIRM.id
                or prior.request.arguments["reservation_id"] != identifier
                or prior.outcome.status != OutcomeStatus.SUCCESS
                or prior.outcome.result["confirmed"] is not True
                or row is None
            ):
                continue
            try:
                details = json.loads(prior.outcome.result["details"])
            except (ValueError, TypeError):
                continue
            confirmed |= details == {
                "action": "cancel_reservation",
                "reservation": row,
            }
        if not confirmed:
            issues.append(f"{position}: actual cancellation details were not confirmed")
        if event.outcome.status != OutcomeStatus.SUCCESS or event.outcome.result is not True:
            issues.append(f"{position}: cancellation did not have a confirmed successful outcome")
        cancelled.add(identifier)
        last_write = position
    return {"conformant": not issues, "issues": tuple(issues)}
