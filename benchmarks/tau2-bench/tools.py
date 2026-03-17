from tau2.domains.airline.tools import *
from tau2.environment.toolkit import TOOL_ATTR, TOOL_TYPE_ATTR
import anchor
from anchor.utils.compile import ToolRegistry, tool_def_from_callable

def setup_airline_tools(tool_registry: ToolRegistry):
    from tau2.domains.airline.utils import AIRLINE_DB_PATH

    airline = AirlineTools(FlightDB.load(AIRLINE_DB_PATH))
    # airline = AirlineTools(FlightDB(flights={}, users={}, reservations={}))

    all_tools = [
        tool for tool in dir(airline) if hasattr(getattr(airline, tool), TOOL_ATTR)
    ]

    defs = {}
    for tool in all_tools:
        tool_fn = getattr(airline, tool)
        tool_def = tool_def_from_callable(tool_fn, tool_registry)
        defs[tool] = tool_def
    return defs
