"""Formal components for the supported native τ² conversational domains."""

from dataclasses import dataclass
from functools import cache
from types import ModuleType


@dataclass(frozen=True)
class Domain:
    name: str
    catalog: type
    plans: type
    policies: type
    task: object
    tools: dict
    native_tools: dict
    writes: frozenset
    normalization: ModuleType
    references: tuple = ()

    def project(self, name, args, raw):
        return self.normalization.wire_result(name, args, raw)


@cache
def domain(name):
    if name == "airline":
        from .tau2_airline import catalog, normalization, plans, policies

        return Domain(
            name,
            catalog.AirlineCatalog,
            plans.AirlinePlans,
            policies.AirlinePolicies,
            policies.TASK,
            catalog.TOOL_MAP,
            catalog.TOOLS,
            catalog.WRITES,
            normalization,
            catalog.REFERENCES,
        )
    if name == "retail":
        from .tau2_retail import catalog, normalization, plans, policies

        return Domain(
            name,
            catalog.RetailCatalog,
            plans.RetailPlans,
            policies.RetailPolicies,
            policies.TASK,
            catalog.TOOL_MAP,
            catalog.TOOLS,
            catalog.WRITES,
            normalization,
            catalog.REFERENCES,
        )
    raise ValueError(f"Unknown native τ² domain {name!r}")
