"""Reusable plan libraries are independent of tool catalogs and policy sets."""

from typing import Protocol

from soteria.language.plans import PlanContract, PlanDefinition
from soteria.language.types import TypeDefinition

__all__ = ["PlanContract", "PlanDefinition", "PlanLibrary"]


class PlanLibrary(Protocol):
    namespace: str
    version: str
    types: tuple[TypeDefinition, ...]
    plans: tuple[PlanDefinition, ...]
