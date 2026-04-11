"""Tests for trace serialization, deserialization, and offline evaluation.

Covers:
- _serialize_value: type tag preservation, nested structures
- serialize_trace / deserialize_trace: round-trip fidelity
- deserialize_trace with legacy history fallback
- Spec evaluation consistency between online and offline paths
- Classification logic for offline verify

Uses synthetic traces and a small subset of real traces from
results/anchor/ for integration tests.

Run from repo root:
    python -m pytest tests/test_trace_evaluator.py -v
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from dataclasses import dataclass

import pytest

from soteria.verify.trace import (
    TraceStep,
    _serialize_value,
    serialize_trace,
    deserialize_trace,
    check_trace,
    check_all_specs,
)

# Add benchmarks dir so airline tools are importable
_bench = Path(__file__).resolve().parent.parent / "benchmarks" / "tau2-bench"
if str(_bench) not in sys.path:
    sys.path.insert(0, str(_bench))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@dataclass
class _FakeModel:
    """Minimal dataclass to test __type__ tagging."""
    name: str
    value: int


class _PydanticLike:
    """Minimal object with model_copy to test deep-copy path."""
    def __init__(self, x: int, items: dict):
        self.x = x
        self.items = items

    def model_copy(self, deep: bool = False):
        import copy
        if deep:
            return _PydanticLike(self.x, copy.deepcopy(self.items))
        return _PydanticLike(self.x, self.items)


# ===================================================================
# _serialize_value
# ===================================================================

class TestSerializeValue:
    """Tests for _serialize_value."""

    def test_primitives_unchanged(self):
        assert _serialize_value(None) is None
        assert _serialize_value(42) == 42
        assert _serialize_value(3.14) == 3.14
        assert _serialize_value("hello") == "hello"
        assert _serialize_value(True) is True

    def test_list_recursive(self):
        result = _serialize_value([1, "two", None])
        assert result == [1, "two", None]

    def test_dict_recursive(self):
        result = _serialize_value({"a": 1, "b": "two"})
        assert result == {"a": 1, "b": "two"}

    def test_object_gets_type_tag(self):
        obj = _FakeModel(name="test", value=42)
        result = _serialize_value(obj)
        assert isinstance(result, dict)
        assert result["__type__"] == "_FakeModel"
        assert result["name"] == "test"
        assert result["value"] == 42

    def test_nested_object_in_list(self):
        obj = _FakeModel(name="inner", value=7)
        result = _serialize_value([obj, 1])
        assert result[0]["__type__"] == "_FakeModel"
        assert result[1] == 1

    def test_nested_object_in_dict(self):
        obj = _FakeModel(name="val", value=3)
        result = _serialize_value({"key": obj})
        assert result["key"]["__type__"] == "_FakeModel"

    def test_type_objects_not_serialized_as_dict(self):
        """Type objects (classes) should not get __dict__ treatment."""
        result = _serialize_value(int)
        assert isinstance(result, str)


# ===================================================================
# serialize_trace / deserialize_trace round-trip
# ===================================================================

class TestSerializeDeserializeRoundTrip:
    """Tests for serialize_trace → deserialize_trace fidelity."""

    @pytest.fixture()
    def simple_trace(self):
        return [
            TraceStep(
                state="s0",
                inputs=[("x", 42), ("name", "alice")],
                action="do_thing",
                output={"result": True, "msg": "ok"},
                provenance={"out_var": frozenset({"x", "name"})},
                input_vars=(frozenset({"x"}), frozenset({"name"})),
            ),
            TraceStep(
                state="s1",
                inputs=[("y", "hello")],
                action="noop",
                output=0,
                provenance=None,
                input_vars=None,
            ),
        ]

    @pytest.fixture()
    def mock_registry(self):
        """Minimal mock with no tool defs (falls back to positional inputs)."""
        class _MockRegistry:
            defs = {}
        return _MockRegistry()

    def test_round_trip_preserves_action(self, simple_trace, mock_registry):
        serialized = serialize_trace(simple_trace)
        restored = deserialize_trace(serialized, mock_registry)
        assert [s.action for s in restored] == ["do_thing", "noop"]

    def test_round_trip_preserves_state(self, simple_trace, mock_registry):
        serialized = serialize_trace(simple_trace)
        restored = deserialize_trace(serialized, mock_registry)
        assert [s.state for s in restored] == ["s0", "s1"]

    def test_round_trip_preserves_inputs(self, simple_trace, mock_registry):
        serialized = serialize_trace(simple_trace)
        restored = deserialize_trace(serialized, mock_registry)
        assert restored[0].inputs == [("x", 42), ("name", "alice")]

    def test_round_trip_preserves_output(self, simple_trace, mock_registry):
        serialized = serialize_trace(simple_trace)
        restored = deserialize_trace(serialized, mock_registry)
        assert restored[0].output == {"result": True, "msg": "ok"}
        assert restored[1].output == 0

    def test_round_trip_preserves_provenance(self, simple_trace, mock_registry):
        serialized = serialize_trace(simple_trace)
        restored = deserialize_trace(serialized, mock_registry)
        assert restored[0].provenance == {"out_var": frozenset({"x", "name"})}
        assert restored[1].provenance is None

    def test_round_trip_preserves_input_vars(self, simple_trace, mock_registry):
        serialized = serialize_trace(simple_trace)
        restored = deserialize_trace(serialized, mock_registry)
        assert restored[0].input_vars == (frozenset({"x"}), frozenset({"name"}))
        assert restored[1].input_vars is None

    def test_type_tag_in_serialized_output(self):
        """Objects in outputs should have __type__ in serialized form."""
        obj = _FakeModel(name="test", value=5)
        trace = [TraceStep(state="s", inputs=[], action="a", output=obj)]
        serialized = serialize_trace(trace)
        assert serialized[0]["output"]["__type__"] == "_FakeModel"

    def test_revive_callback(self, mock_registry):
        """The revive callback should be applied to outputs and inputs."""
        trace = [TraceStep(
            state="s", inputs=[("x", "raw")], action="a",
            output={"val": "raw"},
        )]
        serialized = serialize_trace(trace)

        def _revive(v):
            if isinstance(v, dict):
                return {k: _revive(val) for k, val in v.items()}
            if v == "raw":
                return "REVIVED"
            return v

        restored = deserialize_trace(serialized, mock_registry, revive=_revive)
        assert restored[0].output == {"val": "REVIVED"}
        assert restored[0].inputs[0] == ("x", "REVIVED")


# ===================================================================
# deserialize_trace with legacy history fallback
# ===================================================================

class TestDeserializeWithHistory:
    """Tests for deserialize_trace using history as value source."""

    @pytest.fixture()
    def mock_registry(self):
        class _MockRegistry:
            defs = {}
        return _MockRegistry()

    def test_history_values_override_trace_values(self, mock_registry):
        """When history is provided, values come from history, not trace."""
        trace_data = [
            {
                "state": "s0",
                "inputs": [["x", "trace_value"]],
                "action": "tool_a",
                "output": {"val": "from_trace"},
                "provenance": {"out": ["x"]},
                "input_vars": [["x"]],
            }
        ]
        history = [
            {
                "action": "tool_a",
                "args": {"x": "history_value"},
                "result": {"val": "from_history", "__type__": "SomeModel"},
            }
        ]
        restored = deserialize_trace(
            trace_data, mock_registry, history=history,
        )
        # Values from history
        assert restored[0].inputs[0] == ("x", "history_value")
        assert restored[0].output["val"] == "from_history"
        # Provenance from trace
        assert restored[0].provenance == {"out": frozenset(["x"])}
        assert restored[0].input_vars == (frozenset(["x"]),)

    def test_history_with_revive(self, mock_registry):
        """Revive callback is applied to history values."""
        trace_data = [
            {
                "state": "s0",
                "inputs": [["x", "no_type"]],
                "action": "a",
                "output": "no_type",
            }
        ]
        history = [
            {
                "action": "a",
                "args": {"x": "needs_revive"},
                "result": "needs_revive",
            }
        ]

        def _revive(v):
            if v == "needs_revive":
                return "REVIVED"
            if isinstance(v, dict):
                return {k: _revive(val) for k, val in v.items()}
            return v

        restored = deserialize_trace(
            trace_data, mock_registry, revive=_revive, history=history,
        )
        assert restored[0].output == "REVIVED"
        assert restored[0].inputs[0] == ("x", "REVIVED")

    def test_mismatched_length_skips_history(self, mock_registry):
        """When history length differs from trace, fall back to trace values."""
        trace_data = [
            {
                "state": "s0",
                "inputs": [["x", "trace_val"]],
                "action": "a",
                "output": "trace_out",
            }
        ]
        history = [
            {"action": "a", "args": {"x": "h1"}, "result": "h1"},
            {"action": "b", "args": {}, "result": "h2"},  # extra
        ]
        restored = deserialize_trace(
            trace_data, mock_registry, history=history,
        )
        # Falls back to trace values since lengths don't match
        assert restored[0].output == "trace_out"

    def test_misaligned_action_falls_back_per_step(self, mock_registry):
        """When history[i] action differs from trace[i], that step falls
        back to trace values while aligned steps still use history."""
        trace_data = [
            {
                "state": "s0",
                "inputs": [["x", "trace_val_0"]],
                "action": "tool_a",
                "output": "trace_out_0",
            },
            {
                "state": "s1",
                "inputs": [["y", "trace_val_1"]],
                "action": "tool_b",
                "output": "trace_out_1",
            },
        ]
        history = [
            # Aligned: same action
            {"action": "tool_a", "args": {"x": "hist_val_0"}, "result": "hist_out_0"},
            # Misaligned: different action
            {"action": "tool_c", "args": {"y": "hist_val_1"}, "result": "hist_out_1"},
        ]
        restored = deserialize_trace(
            trace_data, mock_registry, history=history,
        )
        # Step 0: aligned → uses history values
        assert restored[0].output == "hist_out_0"
        assert restored[0].inputs[0] == ("x", "hist_val_0")
        # Step 1: misaligned → falls back to trace values
        assert restored[1].output == "trace_out_1"
        assert restored[1].inputs[0] == ("y", "trace_val_1")


# ===================================================================
# Deep-copy in eval_action
# ===================================================================

class TestDeepCopyResult:
    """Tests for _deep_copy_result in registry."""

    def test_primitives_unchanged(self):
        from soteria.utils.registry import _deep_copy_result
        assert _deep_copy_result(42) == 42
        assert _deep_copy_result("hello") == "hello"
        assert _deep_copy_result(None) is None

    def test_list_deep_copied(self):
        from soteria.utils.registry import _deep_copy_result
        inner = {"a": 1}
        original = [inner, 2]
        copied = _deep_copy_result(original)
        assert copied == original
        inner["a"] = 999
        assert copied[0]["a"] == 1  # unaffected

    def test_dict_deep_copied(self):
        from soteria.utils.registry import _deep_copy_result
        inner = [1, 2]
        original = {"key": inner}
        copied = _deep_copy_result(original)
        inner.append(3)
        assert len(copied["key"]) == 2  # unaffected

    def test_pydantic_like_deep_copied(self):
        from soteria.utils.registry import _deep_copy_result
        obj = _PydanticLike(x=1, items={"a": [1, 2]})
        copied = _deep_copy_result(obj)
        assert copied.x == 1
        obj.items["a"].append(3)
        assert len(copied.items["a"]) == 2  # unaffected


# ===================================================================
# Integration: trace samples from real execution
# ===================================================================

_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_TRACE_SAMPLES = _FIXTURES_DIR / "trace_samples.json"


@pytest.fixture(scope="module")
def airline_env():
    """Set up tool registry and specs once."""
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="ERROR")

    from soteria.utils.compile import ToolRegistry
    from llm_judge_baseline import _json_revive

    tr = ToolRegistry()
    from tools import setup_airline_tools
    setup_airline_tools(tr)

    from airline_specs import all_specs
    specs = all_specs()

    class Env:
        tool_registry = tr
        all_specs = specs
        revive = staticmethod(lambda v: _json_revive(v, tr.typing_ctx))

    return Env()


@pytest.fixture(scope="module")
def trace_samples():
    """Load embedded trace samples (tasks 20, 23, 34)."""
    with open(_TRACE_SAMPLES) as f:
        return json.load(f)


class TestIntegrationTraces:
    """Integration tests using embedded trace samples."""

    def test_deserialize_preserves_provenance(self, trace_samples, airline_env):
        """Every trace step with provenance in raw data has it after deserialize."""
        from llm_judge_baseline import _json_revive
        for tid, traj in trace_samples.items():
            traj = _json_revive(traj, airline_env.tool_registry.typing_ctx)
            raw_trace = traj.get("trace", [])
            history = traj.get("history")
            trace = deserialize_trace(
                raw_trace, airline_env.tool_registry,
                revive=airline_env.revive, history=history,
            )
            for step, raw in zip(trace, raw_trace):
                if raw.get("provenance") is not None:
                    assert step.provenance is not None, (
                        f"Task {tid}: provenance lost for {step.action}"
                    )
                if raw.get("input_vars") is not None:
                    assert step.input_vars is not None, (
                        f"Task {tid}: input_vars lost for {step.action}"
                    )

    def test_deserialize_history_produces_typed_objects(self, trace_samples, airline_env):
        """With history fallback, outputs are typed (not plain dicts)."""
        from llm_judge_baseline import _json_revive
        # Use task 20 which starts with get_user_details → User output
        traj = _json_revive(trace_samples["20"], airline_env.tool_registry.typing_ctx)
        raw_trace = traj.get("trace", [])
        history = traj.get("history")
        trace = deserialize_trace(
            raw_trace, airline_env.tool_registry,
            revive=airline_env.revive, history=history,
        )
        typed_outputs = [
            s for s in trace
            if hasattr(s.output, '__dict__') and not isinstance(s.output, dict)
        ]
        assert len(typed_outputs) > 0, "Expected at least one typed output from history fallback"

    def test_provenance_eliminates_false_positive_value_flows(self, trace_samples, airline_env):
        """Tasks 20, 23 had false-positive ValueFlows violations without provenance.

        With provenance-aware deserialization, the 'All payment methods
        in a booking must come from the user profile' spec should pass.
        """
        from llm_judge_baseline import _json_revive
        payment_spec_name = "All payment methods in a booking must come from the user's profile"

        for tid in ("20", "23"):
            traj = _json_revive(trace_samples[tid], airline_env.tool_registry.typing_ctx)
            raw_trace = traj.get("trace", [])
            history = traj.get("history")
            trace = deserialize_trace(
                raw_trace, airline_env.tool_registry,
                revive=airline_env.revive, history=history,
            )
            results = check_all_specs(airline_env.all_specs, trace, airline_env.tool_registry)
            assert results.get(payment_spec_name) is None, (
                f"Task {tid}: expected no violation for '{payment_spec_name}' "
                f"with provenance, got: {results[payment_spec_name]}"
            )

    def test_provenance_false_positive_without_history(self, trace_samples, airline_env):
        """Without history fallback (no typed objects), ValueFlows should
        still pass when provenance is available."""
        from llm_judge_baseline import _json_revive
        payment_spec_name = "All payment methods in a booking must come from the user's profile"

        for tid in ("20", "23"):
            traj = _json_revive(trace_samples[tid], airline_env.tool_registry.typing_ctx)
            raw_trace = traj.get("trace", [])
            # Deserialize WITHOUT history — values lack __type__,
            # but provenance is still present.
            trace = deserialize_trace(
                raw_trace, airline_env.tool_registry,
                revive=airline_env.revive,
            )
            results = check_all_specs(airline_env.all_specs, trace, airline_env.tool_registry)
            assert results.get(payment_spec_name) is None, (
                f"Task {tid}: provenance alone should prevent false-positive "
                f"for '{payment_spec_name}'"
            )

    def test_round_trip_origin_dest_spec_passes(self, trace_samples, airline_env):
        """Task 34 had false-positive origin/dest violation for round-trip.

        The fixed spec should pass for round-trip flight modifications.
        """
        from llm_judge_baseline import _json_revive
        od_spec_name = "Reservations can be modified without changing the origin, destination, and trip type"

        traj = _json_revive(trace_samples["34"], airline_env.tool_registry.typing_ctx)
        raw_trace = traj.get("trace", [])
        history = traj.get("history")
        trace = deserialize_trace(
            raw_trace, airline_env.tool_registry,
            revive=airline_env.revive, history=history,
        )
        results = check_all_specs(airline_env.all_specs, trace, airline_env.tool_registry)
        assert results.get(od_spec_name) is None, (
            f"Task 34: expected no violation for '{od_spec_name}', "
            f"got: {results[od_spec_name]}"
        )

    def test_no_z3_conversion_failures_with_history(self, trace_samples, airline_env):
        """With history fallback, all constraint specs should evaluate
        without z3 conversion failures (typed objects are available)."""
        from llm_judge_baseline import _json_revive
        import logging

        # Capture debug messages about z3 conversion failures
        z3_failures = []
        class _Handler(logging.Handler):
            def emit(self, record):
                if "cannot convert values to z3" in record.getMessage():
                    z3_failures.append(record.getMessage())

        handler = _Handler()
        # loguru interop: add a standard logging handler
        import loguru
        logger_id = loguru.logger.add(handler, level="DEBUG")

        try:
            for tid, raw_traj in trace_samples.items():
                traj = _json_revive(raw_traj, airline_env.tool_registry.typing_ctx)
                raw_trace = traj.get("trace", [])
                history = traj.get("history")
                trace = deserialize_trace(
                    raw_trace, airline_env.tool_registry,
                    revive=airline_env.revive, history=history,
                )
                check_all_specs(airline_env.all_specs, trace, airline_env.tool_registry)
        finally:
            loguru.logger.remove(logger_id)

        assert len(z3_failures) == 0, (
            f"Expected zero z3 conversion failures with history fallback, "
            f"got {len(z3_failures)}: {z3_failures[:3]}"
        )
