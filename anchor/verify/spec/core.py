"""Specification language and templates for """
import z3
from loguru import logger
from typing import Callable
from abc import ABC

from anchor.verify.expr_parser import parse_expr
from .pgraph import ProvGraph, provenance_graph_of
from anchor.plan.plan import Plan
from anchor.plan.transition import AbsState


class Verifier:
    def __init__(self, plan: Plan):
        self.specs = []
        self.plan = plan
        self.pgraph = provenance_graph_of(plan)

