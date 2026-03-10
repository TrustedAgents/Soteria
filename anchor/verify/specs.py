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

    def _check(self, solver: z3.Solver, prop: z3.ExprRef, err_msg: str):
        solver.push()
        solver.add(z3.Not(prop))
        if solver.check() == z3.sat:
            self.error(err_msg)
            solver.pop()
            raise Exception(err_msg)
        solver.pop()
        return


class ActionHappened(Spec):
    def __init__(self, action: str | Callable, *props: list[str], desc: str = ""):
        self.action = action
        self.props = props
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
            parsed_assertions = []
            try:
                for prop in self.props:
                    parsed_assertions.append(parse_expr(prop, typing_ctx))
            except Exception as e:
                msg = f"[Spec][{self.__name__}] Failed to parse param/result properties: {e}"
                self.error(msg)
                return False, msg
            s = z3.Solver()
            for _, expr in state.items():
                s.add(expr)
            try:
                for prop, parsed in zip(self.props, parsed_assertions):
                    self._check(s, parsed, f"[Spec][{self.__name__}] Property '{prop}' does not hold in state '{label}'")
            except Exception as e:
                return False, str(e)
        return True, ""
            

def action_happened(action: str | Callable, *props: list[str]) -> ActionHappened:
    return ActionHappened(action, *props)
