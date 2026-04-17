"""Tests for TimeTravel: runtime rewind and incremental replan.

Unit tests use mock tools and plans to exercise the rewind/replan logic
without requiring LLM API access.  Tests marked ``requires_api`` need
a live LLM endpoint and are skipped by default.

Run:
    python -m pytest tests/test_time_travel.py -v
    python -m pytest tests/test_time_travel.py -v --run-api-tests  # with API
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_bench = Path(__file__).resolve().parent.parent / "benchmarks" / "tau2-bench"
if str(_bench) not in sys.path:
    sys.path.insert(0, str(_bench))

from soteria.system import Rule, Snapshot, TraceEvent, effective_trace
from soteria.utils.schemas import ToolDef
from soteria.utils.compile import ToolRegistry


# ---------------------------------------------------------------------------
# Test: ToolDef.mutates_state & ToolRegistry.write_actions
# ---------------------------------------------------------------------------

class TestMutatesState:
    def test_default_false(self):
        td = ToolDef(name="foo", description="test")
        assert td.mutates_state is False

    def test_explicit_true(self):
        td = ToolDef(name="foo", description="test", mutates_state=True)
        assert td.mutates_state is True

    def test_write_actions_property(self):
        reg = ToolRegistry()
        # noop is registered by default, not a write
        assert "noop" not in reg.write_actions

        from soteria.utils.compile import tool_def_from_callable

        def read_tool(x: str) -> str:
            return x

        def write_tool(x: str) -> str:
            return x

        tool_def_from_callable(read_tool, reg, mutates_state=False)
        tool_def_from_callable(write_tool, reg, name="write_tool", mutates_state=True)

        assert "write_tool" in reg.write_actions
        assert "read_tool" not in reg.write_actions

    def test_airline_tools_classification(self):
        """Verify airline tools are classified correctly via tau2 metadata."""
        from tools import setup_airline_tools

        reg = ToolRegistry()
        setup_airline_tools(reg)

        writes = reg.write_actions
        assert "book_reservation" in writes
        assert "cancel_reservation" in writes
        assert "update_reservation_flights" in writes
        assert "send_certificate" in writes

        assert "get_user_details" not in writes
        assert "search_direct_flight" not in writes
        assert "get_reservation_details" not in writes


# ---------------------------------------------------------------------------
# Test: Rule.REWIND and TraceEvent.cached_from
# ---------------------------------------------------------------------------

class TestTraceDataStructures:
    def test_rewind_rule_exists(self):
        assert Rule.REWIND.value == "Rewind"

    def test_trace_event_cached_from_default(self):
        ev = TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b")
        assert ev.cached_from is None

    def test_trace_event_with_cached_from(self):
        original = TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b",
                              action="write_op", result="ok")
        cached = TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b",
                            action="write_op", result="ok",
                            cached_from=original)
        assert cached.cached_from is original

    def test_snapshot_frozen(self):
        snap = Snapshot(label="s1", context={"x": 1}, input_queue=[],
                        output_history=[], trace_len=0,
                        executor_history_len=0, step_index=0)
        with pytest.raises(AttributeError):
            snap.label = "s2"


# ---------------------------------------------------------------------------
# Test: effective_trace
# ---------------------------------------------------------------------------

class TestEffectiveTrace:
    def test_no_rewind(self):
        """Without rewind, effective_trace is identity."""
        events = [
            TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b", action="read1"),
            TraceEvent(rule=Rule.CALL, src_label="b", dst_label="c", action="write1"),
        ]
        assert effective_trace(events) == events

    def test_strips_rewind_events(self):
        events = [
            TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b", action="read1"),
            TraceEvent(rule=Rule.REWIND, src_label="b", dst_label="a",
                       error="rewound"),
            TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b", action="read1"),
        ]
        result = effective_trace(events)
        assert len(result) == 2
        assert all(ev.rule != Rule.REWIND for ev in result)

    def test_resolves_cached_from(self):
        """Cached WRITE events resolve to the original execution event."""
        original_write = TraceEvent(
            rule=Rule.CALL, src_label="b", dst_label="c",
            action="write1", result="original_result",
        )
        cached_write = TraceEvent(
            rule=Rule.CALL, src_label="b", dst_label="c",
            action="write1", result="original_result",
            cached_from=original_write,
        )
        events = [
            TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b", action="read1"),
            cached_write,
            TraceEvent(rule=Rule.CALL, src_label="c", dst_label="d", action="write2"),
        ]
        result = effective_trace(events)
        assert len(result) == 3
        # The cached write should be replaced with the original
        assert result[1] is original_write
        assert result[1].cached_from is None

    def test_full_rewind_scenario(self):
        """Simulate: read → write(ok) → write(fail) → REWIND → read → write(cached) → write(ok)"""
        original_write = TraceEvent(
            rule=Rule.CALL, src_label="b", dst_label="c",
            action="book", result="booked",
        )
        events = [
            # After rewind, fresh read
            TraceEvent(rule=Rule.CALL, src_label="a", dst_label="b",
                       action="search", result="flights2"),
            # Cached write (from before rewind)
            TraceEvent(rule=Rule.CALL, src_label="b", dst_label="c",
                       action="book", result="booked",
                       cached_from=original_write),
            # New write succeeds
            TraceEvent(rule=Rule.CALL, src_label="c", dst_label="d",
                       action="confirm", result="confirmed"),
        ]
        result = effective_trace(events)
        assert len(result) == 3
        assert result[0].action == "search"
        assert result[1] is original_write  # resolved to original
        assert result[2].action == "confirm"


# ---------------------------------------------------------------------------
# Test: Rewind safety (value-flow based)
# ---------------------------------------------------------------------------

class TestRewindSafety:
    """Test _tt_precompute_rewind_safety and _tt_find_rewind_target."""

    @pytest.fixture
    def env(self):
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from soteria.plan import Plan
        from soteria.api.agent import AgentLoop

        tr = ToolRegistry()
        pr = PlanRegistry()

        def search(origin: str, dest: str) -> str:
            return "flight_list"

        def book(flight_id: str) -> str:
            return "booked"

        def confirm(booking_id: str) -> str:
            return "confirmed"

        from soteria.utils.compile import tool_def_from_callable
        tool_def_from_callable(search, tr, mutates_state=False)
        tool_def_from_callable(book, tr, mutates_state=True,
                               post="$__result__ != ''")
        tool_def_from_callable(confirm, tr, mutates_state=True,
                               post="$__result__ != ''")

        agent = AgentLoop(
            tool_registry=tr, plan_registry=pr, specs=[],
            verify=False, enable_time_travel=True,
        )

        class Env:
            tool_registry = tr
            plan_registry = pr
            agent_loop = agent

        return Env()

    def test_independent_write_allows_rewind(self, env):
        """If WRITE B does not depend on READ A's output, A is a safe target."""
        plan_text = """\
plan main {
    inputs { user_id: str }
    requires { user_id != '' }

    start {
        {
            call search(user_id, 'dest')
            flights = $__result__
            goto pick
        }
    }

    pick {
        {
            call book('fixed_flight')
            booking = $__result__
            goto final_write
        }
    }

    final_write {
        {
            call confirm(flights)
            result = $__result__
            goto done
        }
    }

    accepting done
}
"""
        from soteria.plan import Plan
        plans = Plan._parse_legacy_dsl_for_tests(plan_text, env.tool_registry, env.plan_registry)
        plan = list(plans.values())[0]

        downstream = env.agent_loop._tt_precompute_rewind_safety(plan)

        # `start` produces `flights`; `pick.book` uses 'fixed_flight' (literal),
        # not `flights`. So `start` should NOT be connected to `book`.
        # But `final_write.confirm` uses `flights`, which is a WRITE → connected.
        assert "book" not in downstream.get("start", set()), (
            "book does not depend on start's outputs"
        )
        assert "confirm" in downstream.get("start", set()), (
            "confirm depends on flights from start"
        )

    def test_dependent_write_blocks_rewind(self, env):
        """If WRITE B depends on READ A's output, A is NOT safe."""
        plan_text = """\
plan main {
    inputs { user_id: str }
    requires { user_id != '' }

    start {
        {
            call search(user_id, 'dest')
            flights = $__result__
            goto do_book
        }
    }

    do_book {
        {
            call book(flights)
            booking = $__result__
            goto done
        }
    }

    accepting done
}
"""
        from soteria.plan import Plan
        plans = Plan._parse_legacy_dsl_for_tests(plan_text, env.tool_registry, env.plan_registry)
        plan = list(plans.values())[0]

        downstream = env.agent_loop._tt_precompute_rewind_safety(plan)

        # start produces `flights`, book uses `flights` → connected
        assert "book" in downstream.get("start", set()), (
            "book depends on flights from start"
        )


# ---------------------------------------------------------------------------
# Test: LLM-guided rewind target selection
# ---------------------------------------------------------------------------

class TestLLMGuidedRewind:
    """Tests for _tt_find_all_safe_targets, _tt_describe_snapshot,
    and _tt_ask_rewind_target."""

    def test_find_all_safe_targets_returns_multiple(self):
        """Multiple safe targets are returned, most-recent-first."""
        from soteria.system import Snapshot, SystemConfig, PlanID

        snap_a = Snapshot(label="a", context={}, input_queue=[], output_history=[],
                          trace_len=0, executor_history_len=0, step_index=0)
        snap_b = Snapshot(label="b", context={}, input_queue=[], output_history=[],
                          trace_len=1, executor_history_len=1, step_index=1)
        snap_c = Snapshot(label="c", context={}, input_queue=[], output_history=[],
                          trace_len=2, executor_history_len=2, step_index=2)

        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from soteria.api.agent import AgentLoop
        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_snapshots = [snap_a, snap_b, snap_c]
        al._tt_downstream_writes = {"a": set(), "b": set(), "c": set()}

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="d", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )
        targets = al._tt_find_all_safe_targets(config)
        assert len(targets) == 3
        assert targets[0].label == "c"  # most recent first
        assert targets[1].label == "b"
        assert targets[2].label == "a"

    def test_find_all_safe_targets_filters_unsafe(self):
        """Targets with value-flow to executed WRITEs are excluded."""
        from soteria.system import Snapshot, SystemConfig, PlanID

        snap_a = Snapshot(label="a", context={}, input_queue=[], output_history=[],
                          trace_len=0, executor_history_len=0, step_index=0)
        snap_b = Snapshot(label="b", context={}, input_queue=[], output_history=[],
                          trace_len=1, executor_history_len=1, step_index=1)

        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from soteria.api.agent import AgentLoop
        tr = ToolRegistry()
        pr = PlanRegistry()

        from soteria.utils.compile import tool_def_from_callable
        def write_op(x: str) -> str: return x
        tool_def_from_callable(write_op, tr, mutates_state=True)

        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_snapshots = [snap_a, snap_b]
        # State "a" has value flow to "write_op" which was executed
        al._tt_downstream_writes = {"a": {"write_op"}, "b": set()}

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="c", context={}, pending=None),
            input_queue=[], output_history=[],
            trace=[TraceEvent(rule=Rule.CALL, src_label="b", dst_label="c",
                              action="write_op", result="ok")],
        )
        targets = al._tt_find_all_safe_targets(config)
        assert len(targets) == 1
        assert targets[0].label == "b"  # "a" excluded (unsafe)

    def test_deduplicates_by_label(self):
        """Multiple snapshots at the same label → only most recent kept."""
        from soteria.system import Snapshot, SystemConfig, PlanID

        snap1 = Snapshot(label="x", context={"v": 1}, input_queue=[], output_history=[],
                         trace_len=0, executor_history_len=0, step_index=0)
        snap2 = Snapshot(label="x", context={"v": 2}, input_queue=[], output_history=[],
                         trace_len=1, executor_history_len=1, step_index=1)

        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from soteria.api.agent import AgentLoop
        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_snapshots = [snap1, snap2]
        al._tt_downstream_writes = {"x": set()}

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="y", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )
        targets = al._tt_find_all_safe_targets(config)
        assert len(targets) == 1
        assert targets[0].context == {"v": 2}  # most recent

    def test_ask_rewind_target_valid_choice(self):
        """LLM picks a valid safe target → that snapshot is returned."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.api.agent import AgentLoop, _ExecutorAgent
        from soteria.api.executor import Executor, ToolCallPrediction
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from unittest.mock import MagicMock

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_initial_snapshot = Snapshot(
            label="start", context={}, input_queue=[], output_history=[],
            trace_len=0, executor_history_len=0, step_index=0)
        al._tt_snapshots = [al._tt_initial_snapshot]

        snap_a = Snapshot(label="select_flights", context={}, input_queue=[],
                          output_history=[], trace_len=1, executor_history_len=1,
                          step_index=1)
        snap_b = Snapshot(label="select_payment", context={}, input_queue=[],
                          output_history=[], trace_len=2, executor_history_len=2,
                          step_index=2)

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="do_book", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )

        # Mock executor that returns "select_flights" as tool_name
        mock_executor = MagicMock(spec=Executor)
        mock_executor.return_value = ToolCallPrediction(
            tool_name="select_flights", tool_args=None, text="rewinding to flights")

        agent = MagicMock(spec=_ExecutorAgent)
        agent.executor = mock_executor
        agent._build_plan_context.return_value = ""

        result = al._tt_ask_rewind_target(
            [snap_b, snap_a], config, "Not enough seats", agent)
        assert result is snap_a
        assert result.label == "select_flights"

    def test_ask_rewind_target_give_up(self):
        """LLM picks __give_up__ → returns None (escalate to Tier 2)."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.api.agent import AgentLoop, _ExecutorAgent
        from soteria.api.executor import Executor, ToolCallPrediction
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from unittest.mock import MagicMock

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_initial_snapshot = Snapshot(
            label="start", context={}, input_queue=[], output_history=[],
            trace_len=0, executor_history_len=0, step_index=0)
        al._tt_snapshots = [al._tt_initial_snapshot]

        snap = Snapshot(label="a", context={}, input_queue=[], output_history=[],
                        trace_len=0, executor_history_len=0, step_index=0)

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="b", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )

        mock_executor = MagicMock(spec=Executor)
        mock_executor.return_value = ToolCallPrediction(
            tool_name="__give_up__", tool_args=None, text="giving up")

        agent = MagicMock(spec=_ExecutorAgent)
        agent.executor = mock_executor
        agent._build_plan_context.return_value = ""

        result = al._tt_ask_rewind_target([snap], config, "error", agent)
        assert result is None

    def test_ask_rewind_target_invalid_falls_back(self):
        """LLM picks an invalid label → falls back to most recent safe target."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.api.agent import AgentLoop, _ExecutorAgent
        from soteria.api.executor import Executor, ToolCallPrediction
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from unittest.mock import MagicMock

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_initial_snapshot = Snapshot(
            label="start", context={}, input_queue=[], output_history=[],
            trace_len=0, executor_history_len=0, step_index=0)
        al._tt_snapshots = [al._tt_initial_snapshot]

        snap_a = Snapshot(label="a", context={}, input_queue=[], output_history=[],
                          trace_len=0, executor_history_len=0, step_index=0)
        snap_b = Snapshot(label="b", context={}, input_queue=[], output_history=[],
                          trace_len=1, executor_history_len=1, step_index=1)

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="c", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )

        mock_executor = MagicMock(spec=Executor)
        mock_executor.return_value = ToolCallPrediction(
            tool_name="nonexistent_state", tool_args=None, text="wrong")

        agent = MagicMock(spec=_ExecutorAgent)
        agent.executor = mock_executor
        agent._build_plan_context.return_value = ""

        result = al._tt_ask_rewind_target([snap_b, snap_a], config, "error", agent)
        assert result is snap_b  # most recent (first in list)

    def test_find_safe_targets_excludes_failing_state(self):
        """The state where the error occurred is never a rewind candidate."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from soteria.api.agent import AgentLoop

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)

        snap_a = Snapshot(label="choose", context={}, input_queue=[],
                          output_history=[], trace_len=0,
                          executor_history_len=0, step_index=0)
        snap_b = Snapshot(label="act", context={}, input_queue=[],
                          output_history=[], trace_len=1,
                          executor_history_len=1, step_index=1)

        al._tt_snapshots = [snap_a, snap_b]
        al._tt_downstream_writes = {"choose": set(), "act": set()}

        # The error occurred at state "act" (EXEC_FAIL with error)
        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="act", context={}, pending=None),
            input_queue=[], output_history=[],
            trace=[
                TraceEvent(rule=Rule.CALL, src_label="choose",
                           dst_label="act", action="some_tool"),
                TraceEvent(rule=Rule.EXEC_FAIL, src_label="act",
                           action="bad_tool", error="item not found"),
            ],
        )
        targets = al._tt_find_all_safe_targets(config)
        labels = [t.label for t in targets]
        assert "act" not in labels, "Failing state should be excluded"
        assert "choose" in labels

    def test_find_safe_targets_excludes_failing_state_non_exec_fail(self):
        """Failing state is excluded for any error rule, not just EXEC_FAIL."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from soteria.api.agent import AgentLoop

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)

        snap_a = Snapshot(label="s0", context={}, input_queue=[],
                          output_history=[], trace_len=0,
                          executor_history_len=0, step_index=0)
        snap_b = Snapshot(label="s1", context={}, input_queue=[],
                          output_history=[], trace_len=1,
                          executor_history_len=1, step_index=1)

        al._tt_snapshots = [snap_a, snap_b]
        al._tt_downstream_writes = {"s0": set(), "s1": set()}

        # Error at s1 via INVOKE_GUARDRAIL (not EXEC_FAIL)
        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="s1", context={}, pending=None),
            input_queue=[], output_history=[],
            trace=[
                TraceEvent(rule=Rule.CALL, src_label="s0", dst_label="s1",
                           action="tool_a"),
                TraceEvent(rule=Rule.INVOKE_GUARDRAIL, src_label="s1",
                           action="sub_plan", error="precondition failed"),
            ],
        )
        targets = al._tt_find_all_safe_targets(config)
        labels = [t.label for t in targets]
        assert "s1" not in labels, "Failing state should be excluded for any error rule"
        assert "s0" in labels

    def test_ask_rewind_excludes_tried_targets(self):
        """Already-tried rewind targets are excluded from available_actions."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.api.agent import AgentLoop, _ExecutorAgent
        from soteria.api.executor import Executor, ToolCallPrediction
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from unittest.mock import MagicMock

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_initial_snapshot = Snapshot(
            label="start", context={}, input_queue=[], output_history=[],
            trace_len=0, executor_history_len=0, step_index=0)
        al._tt_snapshots = [al._tt_initial_snapshot]

        snap_a = Snapshot(label="a", context={}, input_queue=[],
                          output_history=[], trace_len=0,
                          executor_history_len=0, step_index=0)
        snap_b = Snapshot(label="b", context={}, input_queue=[],
                          output_history=[], trace_len=1,
                          executor_history_len=1, step_index=1)

        # Mark "b" as already tried
        al._tt_tried_rewind_targets = ["b"]

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="c", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )

        mock_executor = MagicMock(spec=Executor)
        # The LLM will be forced to pick "a" since "b" is excluded
        mock_executor.return_value = ToolCallPrediction(
            tool_name="a", tool_args=None, text="picking a")

        agent = MagicMock(spec=_ExecutorAgent)
        agent.executor = mock_executor
        agent._build_plan_context.return_value = ""

        result = al._tt_ask_rewind_target([snap_b, snap_a], config, "error", agent)

        # Verify "b" was not offered as an available action
        call_kwargs = mock_executor.call_args
        available = call_kwargs.kwargs.get("available_actions",
                    call_kwargs[1].get("available_actions", []))
        assert "b" not in available, "Already-tried target should be excluded"
        assert "a" in available
        assert result is snap_a

    def test_ask_rewind_allows_tried_when_all_exhausted(self):
        """When all targets have been tried, they become available again."""
        from soteria.system import Snapshot, SystemConfig, PlanID
        from soteria.api.agent import AgentLoop, _ExecutorAgent
        from soteria.api.executor import Executor, ToolCallPrediction
        from soteria.utils.compile import ToolRegistry, PlanRegistry
        from unittest.mock import MagicMock

        tr = ToolRegistry()
        pr = PlanRegistry()
        al = AgentLoop(tool_registry=tr, plan_registry=pr, specs=[],
                       verify=False, enable_time_travel=True)
        al._tt_initial_snapshot = Snapshot(
            label="start", context={}, input_queue=[], output_history=[],
            trace_len=0, executor_history_len=0, step_index=0)
        al._tt_snapshots = [al._tt_initial_snapshot]

        snap_a = Snapshot(label="a", context={}, input_queue=[],
                          output_history=[], trace_len=0,
                          executor_history_len=0, step_index=0)

        # ALL targets already tried
        al._tt_tried_rewind_targets = ["a"]

        config = SystemConfig(
            agent=lambda x: x,
            plan_id=PlanID(label="c", context={}, pending=None),
            input_queue=[], output_history=[], trace=[],
        )

        mock_executor = MagicMock(spec=Executor)
        mock_executor.return_value = ToolCallPrediction(
            tool_name="a", tool_args=None, text="last resort")

        agent = MagicMock(spec=_ExecutorAgent)
        agent.executor = mock_executor
        agent._build_plan_context.return_value = ""

        result = al._tt_ask_rewind_target([snap_a], config, "error", agent)

        # When all exhausted, tried targets should be available again
        call_kwargs = mock_executor.call_args
        available = call_kwargs.kwargs.get("available_actions",
                    call_kwargs[1].get("available_actions", []))
        assert "a" in available, "All-exhausted targets should be re-offered"
        assert result is snap_a


# ---------------------------------------------------------------------------
# Test: Integration (requires API)
# ---------------------------------------------------------------------------

@pytest.mark.requires_api
class TestTimeTravelIntegration:
    """Integration tests requiring a live LLM.
    Run with: pytest -m requires_api --run-api-tests
    """

    def test_task8_rewind(self):
        """Task 8 ('Not enough seats') should recover via rewind."""
        # This test requires the full airline benchmark setup + LLM API
        pass
