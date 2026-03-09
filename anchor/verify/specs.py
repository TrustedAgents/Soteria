"""Specification language and templates for """
import z3
from loguru import logger
from typing import Callable
from abc import ABC

from anchor.verify.expr_parser import parse_expr
from anchor.plan.plan import Plan
from anchor.plan.transition import State


class Spec(ABC):
    def info(self, msg: str):
        logger.info(f"[Spec][{self.__name__}] {msg}")
    def warning(self, msg: str):
        logger.warning(f"[Spec][{self.__name__}] {msg}")
    def error(self, msg: str):
        logger.error(f"[Spec][{self.__name__}] {msg}")


class ActionHappened(Spec):
    def __init__(self, action: str | Callable, param_prop: str = "true", result_prop: str = "true", desc: str = ""):
        self.action = action
        self.param_prop = param_prop
        self.result_prop = result_prop
        self.asserts_state = []

    def assert_at(self, *label: str):
        self.asserts_state += label
        return self
    
    def do_assert(self, plan: Plan) -> tuple[bool, str]:
        for label in self.asserts_state:
            if label not in plan.states:
                self.warning(f"[Spec][{self.__name__}] State '{label}' not found in plan ... ignored")
                continue
            state = plan.states[label]
            typing_ctx = plan.typing_ctx.get(label)
            if typing_ctx is None:
                self.warning(f"[Spec][{self.__name__}] No typing context for state '{label}' ... can't check spec")
                continue
            try:
                param_expr = parse_expr(self.param_prop, typing_ctx)
                result_expr = parse_expr(self.result_prop, typing_ctx)
            except Exception as e:
                msg = f"[Spec][{self.__name__}] Failed to parse param/result properties: {e}"
                self.error(msg)
                return False, msg
            

def action_happened(action: str | Callable, param_prop: str = "true", result_prop: str = "true") -> ActionHappened:
    return ActionHappened(action, param_prop, result_prop)
