"""Tests for the PVSG Worklist."""
import pytest
import z3

from soteria.api.pvsg import Worklist, WorklistStep, render_plan_and_context
from soteria.plan import Plan
from soteria.plan.transition import Transition
from soteria.utils.registry import ToolRegistry
from soteria.utils.schemas import ToolDef, ParamDef


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_linear_plan(name: str = "test") -> Plan:
    """A -> B -> C (accepting)."""
    return Plan(
        name=name,
        states={"A": {}, "B": {}, "C": {}, "done": {}},
        concrete_initial_ctx={},
        actions={"get_info", "validate", "submit"},
        contracts={},
        initial_states={"A"},
        transitions=[
            Transition(src="A", dst="B", action="get_info",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
            Transition(src="B", dst="C", action="validate",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.BoolSort(),
                       contract=None),
            Transition(src="C", dst="done", action="submit",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
        ],
        accepting={"done"},
    )


def _make_branching_plan() -> Plan:
    """A -> BRANCH: B1 (guard1) or B2 (guard2) -> C (accepting)."""
    x = z3.Int("x")
    return Plan(
        name="branching",
        states={"start": {}, "branch": {}, "merge": {}, "end": {}},
        concrete_initial_ctx={},
        actions={"fetch", "path_a", "path_b", "finish"},
        contracts={},
        initial_states={"start"},
        transitions=[
            Transition(src="start", dst="branch", action="fetch",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
            Transition(src="branch", dst="merge", action="path_a",
                       args=(), raw_args=(), guard=x > 0,
                       update={}, return_type=z3.StringSort(),
                       contract=None),
            Transition(src="branch", dst="merge", action="path_b",
                       args=(), raw_args=(), guard=x <= 0,
                       update={}, return_type=z3.StringSort(),
                       contract=None),
            Transition(src="merge", dst="end", action="finish",
                       args=(), raw_args=(), guard=z3.BoolVal(True),
                       update={}, return_type=z3.StringSort(),
                       contract=None),
        ],
        accepting={"end"},
    )


def _make_registry() -> ToolRegistry:
    reg = ToolRegistry()
    for name in ["get_info", "validate", "submit", "fetch", "path_a", "path_b", "finish"]:
        td = ToolDef(name=name, description=f"Tool {name}",
                     parameters=[ParamDef(name="arg", type="str")])
        reg.register(td)
    return reg


# ---------------------------------------------------------------------------
# Worklist construction
# ---------------------------------------------------------------------------

class TestWorklistConstruction:

    def test_linear_plan_produces_ordered_steps(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        actions = [s.action for s in wl.steps]
        assert actions == ["get_info", "validate", "submit"]

    def test_steps_have_unique_ids(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        ids = [s.id for s in wl.steps]
        assert len(ids) == len(set(ids))

    def test_all_steps_start_as_todo(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        assert all(s.status == "TODO" for s in wl.steps)

    def test_branching_plan_has_branch_group(self):
        plan = _make_branching_plan()
        wl = Worklist(plan)
        branch_steps = [s for s in wl.steps if s.branch_group is not None]
        assert len(branch_steps) >= 2
        bg_ids = {s.branch_group for s in branch_steps}
        assert len(bg_ids) == 1

    def test_state_descriptions_used(self):
        plan = _make_linear_plan()
        descs = {"A": "Retrieve entity details", "B": "Validate conditions"}
        wl = Worklist(plan, state_descriptions=descs)
        a_step = next(s for s in wl.steps if s.state_label == "A")
        assert "Retrieve entity details" in a_step.description

    def test_tool_registry_fallback_description(self):
        plan = _make_linear_plan()
        reg = _make_registry()
        wl = Worklist(plan, tool_registry=reg)
        a_step = next(s for s in wl.steps if s.action == "get_info")
        assert "get_info" in a_step.description.lower() or "Tool" in a_step.description


# ---------------------------------------------------------------------------
# Worklist operations
# ---------------------------------------------------------------------------

class TestWorklistOperations:

    def test_mark_done_by_action(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        step_id = wl.mark_done("get_info")
        assert step_id is not None
        assert wl.steps[0].status == "DONE"

    def test_mark_done_returns_none_for_unknown(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        assert wl.mark_done("nonexistent") is None

    def test_mark_skipped(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        wl.mark_skipped(1)
        assert wl.steps[0].status == "SKIPPED"

    def test_branch_auto_skip_siblings(self):
        plan = _make_branching_plan()
        wl = Worklist(plan)
        branch_steps = [s for s in wl.steps if s.branch_group is not None]
        assert len(branch_steps) >= 2

        wl.mark_done(branch_steps[0].action)
        assert branch_steps[0].status == "DONE"
        for sibling in branch_steps[1:]:
            assert sibling.status == "SKIPPED"

    def test_is_complete_linear(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        assert not wl.is_complete()

        for s in wl.steps:
            wl.mark_done(s.action)
        assert wl.is_complete()

    def test_is_complete_with_branch(self):
        plan = _make_branching_plan()
        wl = Worklist(plan)
        assert not wl.is_complete()

        for s in wl.steps:
            if s.status == "TODO":
                wl.mark_done(s.action)
        assert wl.is_complete()

    def test_pre_mark_from_context(self):
        plan = _make_linear_plan()
        ctx = {"get_info_result": {"id": "123"}}
        wl = Worklist(plan, execution_context=ctx)
        info_step = next(s for s in wl.steps if s.action == "get_info")
        assert info_step.status == "DONE"


# ---------------------------------------------------------------------------
# Plan guidance rendering
# ---------------------------------------------------------------------------

class TestRenderPlanGuidance:

    def test_renders_plan_name(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        output = render_plan_and_context(plan, wl)
        assert "test" in output

    def test_renders_step_status(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        wl.mark_done("get_info")
        output = render_plan_and_context(plan, wl)
        assert "Completed" in output

    def test_renders_execution_context(self):
        plan = _make_linear_plan()
        wl = Worklist(plan)
        ctx = {"user_id": "u123"}
        output = render_plan_and_context(plan, wl, ctx)
        assert "user_id" in output
        assert "u123" in output
