"""Tests for the runtime spec guard (PVSG mode).

Tests safety/liveness classification, pre-execution blocking,
post-execution commit, and liveness checking at completion.
"""
import pytest
import z3

from soteria.verify.spec_guard import (
    SpecGuard,
    SpecViolation,
    classify_spec_for_action,
)
from soteria.verify.language.core import (
    ForallCall, ExistsCall,
    And, Or, Implies,
    HappensBefore, Constraint, ValueFlows,
    QCall, QVar,
    InputOf, OutputOf,
)
from soteria.verify.trace import TraceStep
from soteria.utils.registry import ToolRegistry
from soteria.utils.schemas import ToolDef, ParamDef


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _call(name: str, action: str) -> QCall:
    return QCall(name, action=action)


def _make_registry(*tool_names: str) -> ToolRegistry:
    """Create a minimal ToolRegistry with dummy tool definitions."""
    reg = ToolRegistry()
    for name in tool_names:
        td = ToolDef(
            name=name,
            description=f"Tool {name}",
            parameters=[ParamDef(name="arg1", type="str")],
        )
        reg.register(td)
    return reg


def _step(action: str, args: dict | None = None, output=None) -> TraceStep:
    inputs = list((args or {}).items())
    return TraceStep(state="pvsg", inputs=inputs, action=action, output=output)


# ---------------------------------------------------------------------------
# classify_spec_for_action
# ---------------------------------------------------------------------------

class TestClassifySpecForAction:

    def test_forall_with_happens_before_predecessor_is_safety(self):
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=And(
            HappensBefore(c_check, c_cancel),
        ), fix=""))
        assert classify_spec_for_action(spec, "cancel") == "safety"

    def test_forall_with_happens_before_successor_is_liveness(self):
        c_do = _call("c_do", "do_action")
        c_follow = _call("c_follow", "follow_up")
        spec = ForallCall(c_do, fix="", body=ExistsCall(c_follow, body=And(
            HappensBefore(c_do, c_follow),
        ), fix=""))
        assert classify_spec_for_action(spec, "do_action") == "liveness"

    def test_unrelated_action_is_irrelevant(self):
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=And(
            HappensBefore(c_check, c_cancel),
        ), fix=""))
        assert classify_spec_for_action(spec, "unrelated") == "irrelevant"

    def test_inner_action_reference_is_irrelevant(self):
        """Inner existential actions can only provide witnesses, never violate."""
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=And(
            HappensBefore(c_check, c_cancel),
        ), fix=""))
        assert classify_spec_for_action(spec, "check") == "irrelevant"

    def test_implies_classifies_conclusion(self):
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=Implies(
            ExistsCall(c_check, body=HappensBefore(c_check, c_cancel), fix=""),
            ExistsCall(c_check, body=HappensBefore(c_check, c_cancel), fix=""),
        ))
        assert classify_spec_for_action(spec, "cancel") == "safety"

    def test_or_with_mixed_children(self):
        c_a = _call("c_a", "action_a")
        c_b = _call("c_b", "action_b")
        c_c = _call("c_c", "action_c")
        spec = ForallCall(c_a, fix="", body=Or(
            ExistsCall(c_b, body=HappensBefore(c_b, c_a), fix=""),
            ExistsCall(c_c, body=HappensBefore(c_a, c_c), fix=""),
        ))
        result = classify_spec_for_action(spec, "action_a")
        assert result == "safety"


# ---------------------------------------------------------------------------
# SpecGuard — pre-execution checks
# ---------------------------------------------------------------------------

class TestSpecGuardPreExecution:

    def test_blocks_when_predecessor_missing(self):
        """ForAll(cancel, Exists(check, before(check, cancel))) should
        block cancel when no check exists in trace."""
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=
            HappensBefore(c_check, c_cancel),
        fix=""))

        reg = _make_registry("cancel", "check")
        guard = SpecGuard([(spec, True)], reg)

        violation = guard.check_proposed_action("cancel", {"arg1": "r123"})
        assert violation is not None
        assert "check" in violation.error.lower() or "cancel" in violation.error.lower()

    def test_passes_when_predecessor_exists(self):
        """Same spec, but check is already in trace."""
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=
            HappensBefore(c_check, c_cancel),
        fix=""))

        reg = _make_registry("cancel", "check")
        guard = SpecGuard([(spec, True)], reg)
        guard.commit_action("check", {"arg1": "flights"}, True)

        violation = guard.check_proposed_action("cancel", {"arg1": "r123"})
        assert violation is None

    def test_irrelevant_action_not_checked(self):
        """Proposing an action not referenced by any spec should pass."""
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=
            HappensBefore(c_check, c_cancel),
        fix=""))

        reg = _make_registry("cancel", "check", "lookup")
        guard = SpecGuard([(spec, True)], reg)

        violation = guard.check_proposed_action("lookup", {"arg1": "u1"})
        assert violation is None

    def test_liveness_spec_not_checked_pre_execution(self):
        """Liveness specs should not block pre-execution."""
        c_do = _call("c_do", "do_action")
        c_follow = _call("c_follow", "follow_up")
        spec = ForallCall(c_do, fix="", body=ExistsCall(c_follow, body=
            HappensBefore(c_do, c_follow),
        fix=""))

        reg = _make_registry("do_action", "follow_up")
        guard = SpecGuard([(spec, True)], reg)

        violation = guard.check_proposed_action("do_action", {"arg1": "x"})
        assert violation is None


# ---------------------------------------------------------------------------
# SpecGuard — post-execution commit
# ---------------------------------------------------------------------------

class TestSpecGuardCommit:

    def test_commit_grows_trace(self):
        reg = _make_registry("action_a")
        guard = SpecGuard([], reg)
        assert len(guard.trace) == 0

        guard.commit_action("action_a", {"arg1": "v1"}, "result1")
        assert len(guard.trace) == 1
        assert guard.trace[0].action == "action_a"
        assert guard.trace[0].output == "result1"

    def test_commit_returns_none_when_no_specs(self):
        reg = _make_registry("action_a")
        guard = SpecGuard([], reg)
        v = guard.commit_action("action_a", {"arg1": "v1"}, "result1")
        assert v is None


# ---------------------------------------------------------------------------
# SpecGuard — liveness check at completion
# ---------------------------------------------------------------------------

class TestSpecGuardLiveness:

    def test_liveness_violation_detected_at_completion(self):
        """ForAll(do_action, Exists(follow_up, after)) — if do_action
        was called but follow_up was not, liveness is violated."""
        c_do = _call("c_do", "do_action")
        c_follow = _call("c_follow", "follow_up")
        spec = ForallCall(c_do, fix="", body=ExistsCall(c_follow, body=
            HappensBefore(c_do, c_follow),
        fix=""))

        reg = _make_registry("do_action", "follow_up")
        guard = SpecGuard([(spec, True)], reg)
        guard.commit_action("do_action", {"arg1": "x"}, "done")

        violations = guard.check_liveness()
        assert len(violations) > 0

    def test_liveness_satisfied_after_recovery(self):
        """Same spec, but follow_up is committed after do_action."""
        c_do = _call("c_do", "do_action")
        c_follow = _call("c_follow", "follow_up")
        spec = ForallCall(c_do, fix="", body=ExistsCall(c_follow, body=
            HappensBefore(c_do, c_follow),
        fix=""))

        reg = _make_registry("do_action", "follow_up")
        guard = SpecGuard([(spec, True)], reg)
        guard.commit_action("do_action", {"arg1": "x"}, "done")
        guard.commit_action("follow_up", {"arg1": "y"}, "ok")

        violations = guard.check_liveness()
        assert len(violations) == 0

    def test_no_violations_on_empty_trace(self):
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=
            HappensBefore(c_check, c_cancel),
        fix=""))

        reg = _make_registry("cancel", "check")
        guard = SpecGuard([(spec, True)], reg)
        violations = guard.check_liveness()
        assert len(violations) == 0


# ---------------------------------------------------------------------------
# SpecGuard — prepopulate trace
# ---------------------------------------------------------------------------

class TestSpecGuardPrepopulate:

    def test_prepopulated_trace_satisfies_predecessor(self):
        """Pre-populated check step should satisfy the predecessor
        requirement for cancel."""
        c_cancel = _call("c_cancel", "cancel")
        c_check = _call("c_check", "check")
        spec = ForallCall(c_cancel, fix="", body=ExistsCall(c_check, body=
            HappensBefore(c_check, c_cancel),
        fix=""))

        reg = _make_registry("cancel", "check")
        guard = SpecGuard([(spec, True)], reg)

        prior_step = _step("check", {"arg1": "flights"}, output=True)
        guard.prepopulate_trace([prior_step])

        violation = guard.check_proposed_action("cancel", {"arg1": "r123"})
        assert violation is None


# ---------------------------------------------------------------------------
# SpecGuard — spec-action index efficiency
# ---------------------------------------------------------------------------

class TestSpecGuardIndex:

    def test_only_relevant_specs_checked(self):
        c_a = _call("c_a", "action_a")
        c_b = _call("c_b", "action_b")
        c_p = _call("c_p", "prereq")

        spec_a = ForallCall(c_a, fix="", body=ExistsCall(c_p, body=
            HappensBefore(c_p, c_a),
        fix=""))
        spec_b = ForallCall(c_b, fix="", body=ExistsCall(c_p, body=
            HappensBefore(c_p, c_b),
        fix=""))

        reg = _make_registry("action_a", "action_b", "prereq")
        guard = SpecGuard([(spec_a, True), (spec_b, True)], reg)

        # action_a should only check spec_a (which requires prereq)
        # action_b should only check spec_b
        v_a = guard.check_proposed_action("action_a", {"arg1": "x"})
        assert v_a is not None  # prereq missing

        # action_b should also fail (prereq missing for it too)
        v_b = guard.check_proposed_action("action_b", {"arg1": "y"})
        assert v_b is not None

        # prereq itself shouldn't be blocked by either spec
        v_p = guard.check_proposed_action("prereq", {"arg1": "z"})
        assert v_p is None
