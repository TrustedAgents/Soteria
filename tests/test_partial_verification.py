"""Tests for partial plan verification (PVSG mode)."""
import pytest
import z3

from soteria.plan import Plan
from soteria.plan.transition import Transition
from soteria.verify.verifier import (
    PartialVerificationResult,
    verify_plan_partial,
)
from soteria.utils.exceptions import VerificationError
from soteria.verify.language.core import (
    ForallCall, ExistsCall,
    HappensBefore,
    QCall,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _call(name: str, action: str) -> QCall:
    return QCall(name, action=action)


def _make_simple_plan() -> Plan:
    """Linear plan: start -> mid -> end (accepting)."""
    return Plan(
        name="simple",
        states={"start": {}, "mid": {}, "end": {}},
        concrete_initial_ctx={},
        actions={"action_a", "action_b"},
        contracts={},
        initial_states={"start"},
        transitions=[
            Transition(src="start", dst="mid", action="action_a",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
            Transition(src="mid", dst="end", action="action_b",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
        ],
        accepting={"end"},
    )


def _make_broken_plan() -> Plan:
    """Plan with no accepting states — well-formedness failure."""
    return Plan(
        name="broken",
        states={"start": {}, "mid": {}},
        concrete_initial_ctx={},
        actions={"action_a"},
        contracts={},
        initial_states={"start"},
        transitions=[
            Transition(src="start", dst="mid", action="action_a",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
        ],
        accepting=set(),
        halting=set(),
    )


# ---------------------------------------------------------------------------
# PartialVerificationResult
# ---------------------------------------------------------------------------

class TestPartialVerificationResult:

    def test_dataclass_fields(self):
        plan = _make_simple_plan()
        result = PartialVerificationResult(plan=plan)
        assert result.verified_specs == []
        assert result.unverified_specs == []
        assert result.well_formedness_passed is True

    def test_with_mixed_specs(self):
        plan = _make_simple_plan()
        c_a = _call("c_a", "action_a")
        c_b = _call("c_b", "action_b")
        spec_ok = ForallCall(c_a, fix="", body=ExistsCall(c_b, fix="", body=
            HappensBefore(c_b, c_a)))
        spec_fail = ForallCall(c_b, fix="", body=ExistsCall(c_a, fix="", body=
            HappensBefore(c_a, c_b)))

        result = PartialVerificationResult(
            plan=plan,
            verified_specs=[spec_ok],
            unverified_specs=[spec_fail],
            unverified_reasons=[(spec_fail, "FAIL: test", "fix it")],
        )
        assert len(result.verified_specs) == 1
        assert len(result.unverified_specs) == 1
        assert len(result.unverified_reasons) == 1


# ---------------------------------------------------------------------------
# verify_plan_partial
# ---------------------------------------------------------------------------

class TestVerifyPlanPartial:

    def test_no_specs_returns_empty_verified(self):
        plan = _make_simple_plan()
        result = verify_plan_partial(plan, specs=[], backend="z3")
        assert result.verified_specs == []
        assert result.unverified_specs == []
        assert result.well_formedness_passed is True

    def test_well_formedness_failure_raises(self):
        plan = _make_broken_plan()
        with pytest.raises(VerificationError):
            verify_plan_partial(plan, specs=[], backend="z3")

    def test_all_specs_verified_when_trivial(self):
        """A vacuously true spec (no matching actions) should verify.
        Uses a compiled plan from the parser for full typing context."""
        from soteria.utils.py_parser import parse_plans_py
        from soteria.utils.compile import compile_plans
        from soteria.utils.registry import ToolRegistry
        from soteria.utils.schemas import ToolDef, ParamDef

        source = '''
def main():
    x: str = ''

    @state
    def start():
        x = call(action_a, x)
        goto(done)

    accepting(done)
'''
        plans = parse_plans_py(source)
        reg = ToolRegistry()
        def action_a(arg: str) -> str:
            return arg
        from soteria.utils.compile import tool_def_from_callable
        tool_def_from_callable(action_a, reg)
        from soteria.utils.registry import PlanRegistry
        compiled = compile_plans(plans, reg, PlanRegistry())
        plan = compiled["main"]

        c_x = _call("c_x", "nonexistent_action")
        c_y = _call("c_y", "also_nonexistent")
        spec = ForallCall(c_x, fix="", body=ExistsCall(c_y, fix="", body=
            HappensBefore(c_y, c_x)))

        result = verify_plan_partial(plan, specs=[spec], backend="z3")
        assert len(result.verified_specs) == 1
        assert len(result.unverified_specs) == 0
