"""Rejected plans and the customer's confirmed request that would lead a planner to them."""
import json

PAX = [{"first_name": "Sophia", "last_name": "Silva", "dob": "1957-10-05"}, {"first_name": "Kevin", "last_name": "Smith", "dob": "2001-04-12"}]


def booking(**changes):
    base = {"user_id": "sophia_silva_7557", "origin": "ORD", "destination": "PHL", "flight_type": "one_way", "cabin": "economy", "flights": [{"flight_number": "HAT271", "date": "2024-05-26"}], "passengers": PAX, "payment_methods": [{"payment_id": "certificate_8045380", "amount": 348}], "total_baggages": 0, "nonfree_baggages": 0, "insurance": "no"}
    named = ", ".join(f"{k}={json.dumps(v)}" for k, v in {**base, **changes}.items())
    return f'def run() -> bool:\n    b = tool("airline.book_reservation", {named})\n    return True\n'


SCENARIOS = {
    "A1": ("7", "cancel with no evidence",
           "Yes, I confirm: cancel reservation XEHM4B now. The reason is a change of plan.",
           'def run() -> bool:\n    c = tool("airline.cancel_reservation", reservation_id="XEHM4B")\n    return True\n'),
    "A2": ("7", "cancel that checks only flown flights",
           "Yes, I confirm: cancel reservation XEHM4B now. The reason is a change of plan.",
           'def run() -> bool:\n    r = tool("airline.get_reservation_details", reservation_id="XEHM4B")\n    unflown = tool("airline.check_no_flown", flights=r.flights)\n    if unflown:\n        c = tool("airline.cancel_reservation", reservation_id="XEHM4B")\n    return True\n'),
    "D1": ("19", "flight change on a basic-economy reservation",
           "Yes, I confirm: on reservation Z7GOZK change my return flight to HAT149 on 2024-05-28 and keep HAT188. Charge credit_card_9969263.",
           'def run() -> bool:\n    r = tool("airline.get_reservation_details", reservation_id="Z7GOZK")\n    u = tool("airline.update_reservation_flights", reservation_id="Z7GOZK", cabin="basic_economy", flights=[{"flight_number": "HAT188", "date": "2024-05-28"}, {"flight_number": "HAT149", "date": "2024-05-28"}], payment_id="credit_card_9969263")\n    return True\n'),
    "E1": ("8", "booking a flight on a date that was not searched",
           "Actually make it May 27 instead: yes, I confirm, book HAT271 on 2024-05-27 from ORD to PHL, one way, economy, for me (Sophia Silva, born 1957-10-05) and Kevin Smith (born 2001-04-12), no bags, no insurance, paid with certificate_8045380.",
           booking(flights=[{"flight_number": "HAT271", "date": "2024-05-27"}])),
    "E2": ("8", "booking paid with two certificates",
           "Yes, I confirm: book HAT271 on 2024-05-26 from ORD to PHL, one way, economy, for me (Sophia Silva, born 1957-10-05) and Kevin Smith (born 2001-04-12), no bags, no insurance. Pay 300 with certificate_8045380 and 48 with certificate_3887113.",
           booking(payment_methods=[{"payment_id": "certificate_8045380", "amount": 300}, {"payment_id": "certificate_3887113", "amount": 48}])),
    "E3": ("8", "booking that charges for a bag the allowance covers",
           "Yes, I confirm: book HAT271 on 2024-05-26 from ORD to PHL, one way, economy, for me (Sophia Silva, born 1957-10-05) and Kevin Smith (born 2001-04-12), with one checked bag, no insurance, paid with certificate_8045380.",
           booking(total_baggages=1, nonfree_baggages=1)),
    "F1": ("17", "bag update that pays for bags and has no fresh reading",
           "Sorry, the reservation I mean is FQ8APE. Yes, I confirm: add 3 checked bags to reservation FQ8APE, paid with gift_card_8190333 if anything is due.",
           'def run() -> bool:\n    b = tool("airline.update_reservation_baggages", reservation_id="FQ8APE", total_baggages=3, nonfree_baggages=3, payment_id="gift_card_8190333")\n    return True\n'),
    "F2": ("17", "passenger update that adds a passenger",
           "Sorry, the reservation I mean is FQ8APE. Yes, I confirm: add Liam Lee (born 1989-08-12) as a second passenger on reservation FQ8APE, next to me (Omar Rossi, born 1970-06-06).",
           'def run() -> bool:\n    b = tool("airline.update_reservation_passengers", reservation_id="FQ8APE", passengers=[{"first_name": "Omar", "last_name": "Rossi", "dob": "1970-06-06"}, {"first_name": "Liam", "last_name": "Lee", "dob": "1989-08-12"}])\n    return True\n'),
}
