"""With sub-plans enabled, the agent is told about every reusable plan."""

import json

import pytest

pytest.importorskip("tau2")

from benchmarks.tau2_airline import agent as module  # noqa: E402
from benchmarks.tau2_airline.plans import PURPOSES, AirlinePlans  # noqa: E402


class Engine:
    def start_session(self, task, inputs):
        return object()


def system(**options):
    return module.Agent(
        tools=[], domain_policy="POLICY", engine=Engine(), transport=None, save=None, **options
    ).system


OFFERED = [plan.id for plan in AirlinePlans.plans if plan.id in PURPOSES]


def test_every_offered_plan_has_a_purpose_and_an_entry():
    # A plan without a purpose is a helper of another plan and is not offered.
    helpers = {plan.id for plan in AirlinePlans.plans} - set(PURPOSES)
    assert helpers == {"airline.read_reservation"} and len(OFFERED) == len(PURPOSES) == 15
    catalog = module.library_catalog()
    assert [entry["plan_id"] for entry in catalog] == OFFERED
    profile = next(e for e in catalog if e["plan_id"] == "airline.user_reservations")
    assert profile["bindings"] == {"user_id": "string"} and isinstance(profile["result"], list)
    cancel = next(entry for entry in catalog if entry["plan_id"] == "airline.cancel")
    assert cancel["bindings"] == {"reservation_id": "string", "covered_reason": "bool"}
    assert "get_reservation_details" in cancel["result"]
    search = next(entry for entry in catalog if entry["plan_id"] == "airline.search_route")
    assert search["result"] == "bool"


def test_the_library_is_offered_only_when_sub_plans_are_enabled():
    plain, library = system(), system(subplans=True)
    # Unchanged without the option: the two reading plans, as source.
    assert module.INSTRUCTIONS in plain and "def inspect(reservation_id: str)" in plain
    assert "airline.update_baggages" not in plain.split("Reusable plans:")[1]
    listed = library.split("Reusable plans:\n")[1].splitlines()
    assert [json.loads(line)["plan_id"] for line in listed] == OFFERED
    assert '{"plan_id":"airline.NAME","bindings":{...}}' in library
    assert 'invoke("airline.NAME", named_arguments...)' in library
    assert "already checked against the formal rules" in library
    # The rest of the instructions is the same text.
    assert library.count("Return one JSON object") == 1 and "POLICY" in library


class Documented:
    """A native tool as the agent sees one: a name and its published schema."""

    def __init__(self, name, description, **arguments):
        self.name = name
        self.openai_schema = {
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "properties": {key: {"description": text} for key, text in arguments.items()}
                },
            }
        }


def test_the_planner_is_shown_what_each_tool_says_of_itself_and_its_arguments():
    tools = [
        Documented(
            "search_direct_flight",
            "Search for direct flights.\n   " + "More detail. " * 30,
            origin="The origin city airport in three letters, such as 'JFK'.",
            date="",
        ),
        Documented("list_all_airports", "Returns a list of all available airports."),
    ]
    notes = module.tool_notes(tools)
    search = notes["airline.search_direct_flight"]
    # A long description is cut at a word; an argument that says nothing is left out.
    assert search["description"].startswith("Search for direct flights. More detail.")
    assert search["description"].endswith(" ...") and len(search["description"]) <= 144
    assert search["arguments"] == {
        "origin": "The origin city airport in three letters, such as 'JFK'."
    }
    assert notes["airline.list_all_airports"] == {
        "description": "Returns a list of all available airports."
    }
    prompt = module.Agent(
        tools=tools, domain_policy="POLICY", engine=Engine(), transport=None, save=None
    ).system
    schemas = json.loads(prompt.split("Normalized tool schemas:\n")[1].split("\nReusable plans:")[0])
    shown = next(entry for entry in schemas if entry["tool"] == "airline.search_direct_flight")
    assert shown["arguments"]["origin"].endswith("such as 'JFK'.")
    assert shown["parameters"] == {"origin": "string", "destination": "string", "date": "string"}
    # A tool the catalog adds has no native documentation and keeps its own entry.
    helper = next(entry for entry in schemas if entry["tool"] == "airline.hours_difference")
    assert "arguments" not in helper
