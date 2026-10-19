"""Separate executor bindings around the original tau2 in-memory environment."""

import hashlib
import inspect
import json
from pathlib import Path

from soteria import Soteria
from soteria.adapters.execution import CallableExecutor

from .eligibility import cancellation_facts
from .plans import CancellationPlans
from .policies import TASK, CancellationPolicies
from .tools import CANCEL, CONFIRM, ELIGIBLE, INSPECT, PROFILE_TOOL, AirlineCatalog


class AirlineEnvironment:
    def __init__(self, native, *, confirm):
        self.native, self.confirm_callback = native, confirm
        self.initial = native.db.model_copy(deep=True)
        self.inspected, self.confirmations, self.cancelled = [], [], []

    @classmethod
    def load(cls, data_dir, *, confirm):
        from tau2.domains.airline.data_model import FlightDB
        from tau2.domains.airline.tools import AirlineTools

        return cls(AirlineTools(FlightDB.load(Path(data_dir) / "db.json")), confirm=confirm)

    def profile(self, user_id):
        user = self.native.get_user_details(user_id)
        return {"user_id": user.user_id, "reservations": tuple(user.reservations)}

    def inspect(self, reservation_id):
        row = self.native.get_reservation_details(reservation_id)
        flights = self.native.db.flights
        result = {
            "reservation_id": row.reservation_id,
            "user_id": row.user_id,
            "cabin": row.cabin,
            "insurance": row.insurance,
            "created_at": row.created_at,
            "passengers": tuple(
                {"first_name": person.first_name, "last_name": person.last_name}
                for person in row.passengers
            ),
            "flights": tuple(
                {
                    "flight_number": segment.flight_number,
                    "date": segment.date,
                    "origin": segment.origin,
                    "destination": segment.destination,
                    "departure": flights[segment.flight_number].scheduled_departure_time_est,
                    "arrival": flights[segment.flight_number].scheduled_arrival_time_est,
                    "status": flights[segment.flight_number].dates[segment.date].status,
                }
                for segment in row.flights
            ),
        }
        self.inspected.append(reservation_id)
        return result

    def eligibility(self, reservation_id):
        row = self.native.get_reservation_details(reservation_id)
        flights = {
            segment.flight_number: self.native.db.flights[segment.flight_number].model_dump()
            for segment in row.flights
        }
        return cancellation_facts(row.model_dump(), flights)

    def confirm(self, reservation_id):
        row = self.native.get_reservation_details(reservation_id)
        details = json.dumps(
            {"action": "cancel_reservation", "reservation": row.model_dump()}, sort_keys=True
        )
        answer = self.confirm_callback(details)
        if type(answer) is not bool:
            raise TypeError("Confirmation fixture must return an explicit boolean")
        self.confirmations.append((reservation_id, details, answer))
        return {"reservation_id": reservation_id, "details": details, "confirmed": answer}

    def cancel(self, reservation_id):
        result = self.native.cancel_reservation(reservation_id)
        self.cancelled.append(reservation_id)
        return result.status == "cancelled"

    def engine(self, *, dafny=None):
        return Soteria(
            tools=(AirlineCatalog(),),
            plans=(CancellationPlans(),),
            policies=(CancellationPolicies(),),
            task_types=(TASK,),
            dafny=dafny,
            executor=CallableExecutor(
                AirlineCatalog.tools,
                {
                    PROFILE_TOOL.id: self.profile,
                    INSPECT.id: self.inspect,
                    ELIGIBLE.id: self.eligibility,
                    CONFIRM.id: self.confirm,
                    CANCEL.id: self.cancel,
                },
            ),
        )

    def evaluate(self, case):
        # Use the original tool's state effects and original expected actions,
        # independently of plan progress and our eligibility predicate.
        expected = type(self.native)(self.initial.model_copy(deep=True))
        for identifier in case.expected_cancellations:
            expected.cancel_reservation(identifier)
        return {
            "database_matches": self.native.db.model_dump() == expected.db.model_dump(),
            "required_inspections_present": set(case.required_inspections) <= set(self.inspected),
            "actual_cancellations": tuple(self.cancelled),
            "expected_cancellations": case.expected_cancellations,
            "confirmation_details_present": all(
                bool(details) and answer for _, details, answer in self.confirmations
            ),
        }

    def implementation_manifest(self):
        return {
            f"{definition.__module__}.{definition.__qualname__}": hashlib.sha256(
                Path(inspect.getfile(definition)).read_bytes()
            ).hexdigest()
            for definition in (type(self.native), type(self.native.db))
        }
