"""Tests for verifier bug fixes and new features.

Covers:
- _check_argument decorator fix (args shadowing)
- IsOutputOf / IsInputOf cache fixes
- Solver reset between spec checks
- SolverTimeoutError handling
- Compound type resolution (list[Order], dict[str, Order])
- Invoke arity check at compile time
- correctness.py runtime fixes
- RuntimeError → AgentResult for repeated errors / max steps
- system.py repeated error → graceful return
- max_repeated_errors default = 2

No tau2 submodule required — uses toy tools only.
"""
from __future__ import annotations

import z3
import pytest

from soteria.plan.plan import Plan
from soteria.utils.compile import ToolRegistry, PlanRegistry, tool_def_from_callable
from soteria.utils.registry import type_str_to_sort, _BUILTIN_TYPES_MAP
from soteria.verify.language.core import (
    QCall, QVar, Quantifier, VarRef,
    _check_argument, call, var, output_of, input_of, happens_before,
    formula, value_flows, ForAll, Exists, And, Or, Not, Constraint,
)
from soteria.verify.language.pgraph import SolverTimeoutError


def _make_plan(text: str, tr: ToolRegistry | None = None, pr: PlanRegistry | None = None):
    """Compile a plan DSL string with a fresh registry if none given."""
    tr = tr or ToolRegistry()
    pr = pr or PlanRegistry()
    plans = Plan._parse_legacy_dsl_for_tests(text, tr, pr)
    return plans, tr, pr


# ---------------------------------------------------------------------------
# 1. _check_argument decorator fix
# ---------------------------------------------------------------------------

class TestCheckArgumentDecorator:
    """The decorator should validate argument types by index/name."""

    def test_valid_args_pass(self):
        """Correct types should not raise."""
        c = call("c", "action")
        # output_of expects a QCall — this should work
        result = output_of(c)
        assert result is not None

    def test_invalid_positional_arg_raises(self):
        """Passing a non-Quantifier where Quantifier is expected should raise."""
        with pytest.raises(TypeError, match="must be one of"):
            output_of("not_a_qcall")  # type: ignore

    def test_invalid_kwarg_raises(self):
        """Passing a non-VarRef where VarRef is expected should raise."""
        with pytest.raises(TypeError, match="must be one of"):
            value_flows("not_a_ref", "also_not_a_ref")  # type: ignore

    def test_decorator_does_not_shadow_args(self):
        """Regression: the old decorator shadowed outer *args with inner *args,
        so type checks never ran. This verifies the fix works."""
        # happens_before checks args 0 and 1 are Quantifier
        c = call("c1", "a")
        with pytest.raises(TypeError):
            happens_before(42, c)  # type: ignore


# ---------------------------------------------------------------------------
# 2. Compound type resolution (list[X], dict[K, V])
# ---------------------------------------------------------------------------

class TestCompoundTypeResolution:
    """type_str_to_sort should resolve list[CustomType] and dict[K, V]."""

    @pytest.fixture
    def custom_sorts(self):
        dt = z3.Datatype("MyRecord")
        dt.declare("mk", ("field_a", z3.IntSort()), ("field_b", z3.StringSort()))
        sort = dt.create()
        return {"MyRecord": sort}

    def test_list_of_custom_type(self, custom_sorts):
        sort = type_str_to_sort("list[MyRecord]", custom_sorts)
        assert sort is not None
        # Should be a ListArr (DatatypeSort with mk_list constructor)
        assert isinstance(sort, z3.DatatypeSortRef)

    def test_list_of_builtin(self, custom_sorts):
        sort = type_str_to_sort("list[int]", custom_sorts)
        assert sort == _BUILTIN_TYPES_MAP["list[int]"]

    def test_dict_of_custom_type(self, custom_sorts):
        sort = type_str_to_sort("dict[str, MyRecord]", custom_sorts)
        assert sort is not None
        assert isinstance(sort, z3.DatatypeSortRef)

    def test_unknown_inner_type_raises(self, custom_sorts):
        with pytest.raises(ValueError, match="Unknown type"):
            type_str_to_sort("list[NonExistent]", custom_sorts)

    def test_nested_list(self, custom_sorts):
        """list[list[int]] should resolve recursively."""
        sort = type_str_to_sort("list[list[int]]", custom_sorts)
        assert sort is not None


# ---------------------------------------------------------------------------
# 3. Invoke arity check
# ---------------------------------------------------------------------------

class TestInvokeArityCheck:
    """Compile should reject invoke calls with wrong number of arguments."""

    @pytest.fixture(scope="class")
    def registries(self):
        tr = ToolRegistry()

        def lookup(id: str) -> str:
            return ""

        tool_def_from_callable(lookup, tr, pre="id != ''")

        pr = PlanRegistry()
        # Register a sub-plan with 2 inputs
        sub_text = """
        plan child {
            inputs {
                x: str
                y: str
            }
            requires { x != '' }
            outputs { result: str }
            s0 {
                { call lookup(x)
                  result = $__result__
                  goto done }
            }
            accepting done
        }
        """
        Plan._parse_legacy_dsl_for_tests(sub_text, tr, pr, is_builtin=True)
        return tr, pr

    def test_correct_arity_compiles(self, registries):
        tr, pr = registries
        text = """
        plan main {
            uses child
            inputs {
                a: str = 'hello'
                b: str = 'world'
            }
            s0 {
                {
                    invoke child(a, b) {
                        accepted(r) => { goto done }
                    }
                }
            }
            accepting done
        }
        """
        plans = Plan._parse_legacy_dsl_for_tests(text, tr, pr)
        assert "main" in plans

    def test_wrong_arity_raises(self, registries):
        tr, pr = registries
        text = """
        plan main {
            uses child
            inputs { a: str = 'hello' }
            s0 {
                {
                    invoke child(a) {
                        accepted(r) => { goto done }
                    }
                }
            }
            accepting done
        }
        """
        with pytest.raises(ValueError, match="Arity mismatch"):
            Plan._parse_legacy_dsl_for_tests(text, tr, pr)

    def test_arity_error_shows_signature(self, registries):
        tr, pr = registries
        text = """
        plan main {
            uses child
            inputs { a: str = 'hello' }
            s0 {
                {
                    invoke child(a) {
                        accepted(r) => { goto done }
                    }
                }
            }
            accepting done
        }
        """
        with pytest.raises(ValueError, match="invoke child\\(x, y\\)"):
            Plan._parse_legacy_dsl_for_tests(text, tr, pr)


# ---------------------------------------------------------------------------
# 4. Solver reset between spec checks
# ---------------------------------------------------------------------------

class TestSolverReset:
    """Verifier.check() should reset solver state between specs."""

    @pytest.fixture(scope="class")
    def plan_and_specs(self):
        tr = ToolRegistry()

        def action_a(x: str) -> str:
            return ""

        def action_b(y: str) -> str:
            return ""

        tool_def_from_callable(action_a, tr, pre="x != ''")
        tool_def_from_callable(action_b, tr, pre="y != ''")

        text = """
        plan main {
            inputs { v: str = 'hello' }
            s0 {
                { call action_a(v)
                  r1 = $__result__
                  goto s1 }
            }
            s1 {
                { call action_b(v)
                  r2 = $__result__
                  goto done }
            }
            accepting done
        }
        """
        plans, _, _ = _make_plan(text, tr)
        plan = plans["main"]

        c_a = call("ca", "action_a")
        c_b = call("cb", "action_b")
        spec1 = ForAll(c_a, body=formula(
            lambda x: x != z3.StringVal(""), input_of(c_a, "x"),
            name="a_nonempty",
        ), fix="fix1", desc="spec1")
        spec2 = ForAll(c_b, body=formula(
            lambda y: y != z3.StringVal(""), input_of(c_b, "y"),
            name="b_nonempty",
        ), fix="fix2", desc="spec2")

        return plan, [spec1, spec2]

    def test_both_specs_pass(self, plan_and_specs):
        """Both specs should pass — solver reset prevents accumulation."""
        from soteria.verify.verifier import Verifier
        plan, specs = plan_and_specs
        v = Verifier(plan)
        results = []
        for s in specs:
            ok, msg, fix = v.check(s)
            results.append((ok, msg))
        v.finish()
        assert all(ok for ok, _ in results), f"Expected both specs to pass: {results}"


# ---------------------------------------------------------------------------
# 5. SolverTimeoutError handling
# ---------------------------------------------------------------------------

class TestSolverTimeoutError:
    """SolverTimeoutError should be caught by spec check methods."""

    def test_is_exception(self):
        assert issubclass(SolverTimeoutError, Exception)

    def test_message_preserved(self):
        err = SolverTimeoutError("query timed out on FlowPath")
        assert "FlowPath" in str(err)


# ---------------------------------------------------------------------------
# 6. correctness.py fixes
# ---------------------------------------------------------------------------

class TestCorrectnessHelpers:
    """correctness.py functions should not crash on construction."""

    def test_call_pattern_constructs(self):
        from soteria.verify.correctness import call_pattern
        spec = call_pattern(["action_a", "action_b"])
        assert spec is not None

    def test_happened_at_success_constructs(self):
        from soteria.verify.correctness import happened_at_success
        spec = happened_at_success("action_a")
        assert spec is not None

    def test_happened_at_halt_constructs(self):
        from soteria.verify.correctness import happened_at_halt
        spec = happened_at_halt("action_a")
        assert spec is not None

    def test_happens_before_if_constructs(self):
        from soteria.verify.correctness import happens_before_if
        spec = happens_before_if("a", "b", lambda c1, c2: formula(
            lambda x, y: x == y, input_of(c1, 0), input_of(c2, 0), name="eq"
        ))
        assert spec is not None

    def test_output_consumed_constructs(self):
        from soteria.verify.correctness import output_consumed
        spec = output_consumed("producer", "consumer")
        assert spec is not None


# ---------------------------------------------------------------------------
# 7. Context attribute/method name collision
# ---------------------------------------------------------------------------

class TestContextNameCollision:
    """Context._system_constraints should not shadow get_system_config()."""

    @pytest.fixture
    def plan(self):
        tr = ToolRegistry()
        def noop_action() -> int:
            return 0
        tool_def_from_callable(noop_action, tr)
        text = """
        plan main {
            s0 {
                { call noop_action()
                  r = $__result__
                  goto done }
            }
            accepting done
        }
        """
        plans, _, _ = _make_plan(text, tr)
        return plans["main"]

    def test_method_callable(self, plan):
        from soteria.verify.language.pgraph import Context
        ctx = Context(plan)
        ctx.build()
        # get_system_config should be callable (not shadowed by list attribute)
        result = ctx.get_system_config()
        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_add_system_constraint(self, plan):
        from soteria.verify.language.pgraph import Context
        ctx = Context(plan)
        ctx.add_system_constraint(z3.BoolVal(True))
        assert len(ctx._system_constraints) == 1


# ---------------------------------------------------------------------------
# 8. system.py graceful return on repeated errors / max steps
# ---------------------------------------------------------------------------

class TestSystemRunGraceful:
    """PGAS.run() should return (config, trace) instead of raising
    RuntimeError on repeated errors or max_steps exceeded."""

    def _make_pgas(self, tr, plan, parse_call):
        from soteria.system import PGAS
        from soteria.plan.annotation import Auto
        class MockAgent:
            def __call__(self, *args, **kwargs):
                class P:
                    tool_name = "noop"
                    tool_args = ""
                    text = ""
                return P()
        pgas = PGAS(
            plan=plan,
            policy=lambda l, f, a: Auto(),
            parse_call=parse_call,
            eval_action=tr.eval_action,
            err_tool_call=lambda f, args, reason: f"Error: {reason}",
            err_guard=lambda f, val: f"Post fail: {f}",
            continue_prompt=lambda label, sigma: f"Continue from {label}",
            tool_registry=tr,
        )
        config = pgas.initial_config(MockAgent(), {}, "test")
        return pgas, config

    def test_repeated_error_returns_config(self):
        """Repeated exec-fail should return config, not raise."""
        tr = ToolRegistry()
        def always_fail(x: str) -> str:
            raise ValueError("always fails")
        tool_def_from_callable(always_fail, tr, pre="x != ''")
        text = """
        plan main {
            inputs { v: str = 'hello' }
            s0 {
                { call always_fail(v)
                  r = $__result__
                  goto done }
            }
            accepting done
        }
        """
        plans, tr, _ = _make_plan(text, tr)
        plan = plans["main"]
        pgas, config = self._make_pgas(tr, plan,
            lambda text, actions, sigma: ("always_fail", ("hello",)))
        result_config, trace = pgas.run(config, max_steps=20, max_repeated_errors=2)
        assert trace is not None
        assert len(trace) > 0

    def test_max_steps_returns_config(self):
        """Exceeding max_steps should return config, not raise."""
        tr = ToolRegistry()
        def noop_action() -> int:
            return 0
        tool_def_from_callable(noop_action, tr)
        text = """
        plan main {
            s0 {
                { call noop_action()
                  r = $__result__
                  goto s0 }
            }
            accepting done
        }
        """
        plans, tr, _ = _make_plan(text, tr)
        plan = plans["main"]
        pgas, config = self._make_pgas(tr, plan,
            lambda text, actions, sigma: ("noop_action", ()))
        result_config, trace = pgas.run(config, max_steps=5, max_repeated_errors=0)
        assert trace is not None
        assert len(trace) == 5


# ---------------------------------------------------------------------------
# 9. max_repeated_errors default
# ---------------------------------------------------------------------------

class TestMaxRepeatedErrorsDefault:
    """Default max_repeated_errors should be 2 (max 3 attempts)."""

    def test_system_default(self):
        import inspect
        from soteria.system import PGAS
        sig = inspect.signature(PGAS.run)
        default = sig.parameters["max_repeated_errors"].default
        assert default == 2

    def test_agent_uses_2(self):
        """AgentLoop.run hardcodes max_repeated_errors = 2."""
        import ast
        from pathlib import Path
        source = (Path(__file__).resolve().parent.parent / "src" / "soteria" / "api" / "agent.py").read_text()
        tree = ast.parse(source)
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "max_repeated_errors":
                        if isinstance(node.value, ast.Constant):
                            assert node.value.value == 2
                            found = True
        assert found, "max_repeated_errors = 2 not found in agent.py"


# ---------------------------------------------------------------------------
# 10. ProvGraph.reset_solver
# ---------------------------------------------------------------------------

class TestProvGraphResetSolver:
    """reset_solver should restore base assertions."""

    def test_reset_clears_added_assertions(self):
        from soteria.verify.language.pgraph import ProvGraph

        tr = ToolRegistry()
        def action_x(v: str) -> str:
            return ""
        tool_def_from_callable(action_x, tr, pre="v != ''")
        text = """
        plan main {
            inputs { v: str = 'hello' }
            s0 {
                { call action_x(v)
                  r = $__result__
                  goto done }
            }
            accepting done
        }
        """
        plans, _, _ = _make_plan(text, tr)
        plan = plans["main"]

        pg = ProvGraph(plan)
        # Add extra assertion that makes solver UNSAT
        pg._solver.add(z3.BoolVal(False))
        assert pg._solver.check() == z3.unsat

        # Reset should clear it back to SAT
        pg.reset_solver()
        assert pg._solver.check() == z3.sat
        pg.finish()


# ---------------------------------------------------------------------------
# 11. _flows return type
# ---------------------------------------------------------------------------

class TestFlowsReturnType:
    """_flows should return tuple[bool, proof | None]."""

    def test_return_is_tuple(self):
        from soteria.verify.language.pgraph import ProvGraph

        tr = ToolRegistry()
        def action_x(v: str) -> str:
            return ""
        tool_def_from_callable(action_x, tr, pre="v != ''", post="true")
        text = """
        plan main {
            inputs { v: str = 'hello' }
            s0 {
                { call action_x(v)
                  r = $__result__
                  goto done }
            }
            accepting done
        }
        """
        plans, _, _ = _make_plan(text, tr)
        plan = plans["main"]
        pg = ProvGraph(plan)

        v_node = pg.vnode_of("v", "s0")
        # Find the result variable at 'done' — name includes a unique suffix
        done_vars = [vn for vn in pg.ctx._var_map
                     if vn.endswith("@done") and "$__result__" in vn]
        assert done_vars, "No result variable found at 'done'"
        r_node = pg.ctx._var_map[done_vars[0]].z3_node
        result = pg._flows(v_node, r_node)
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], bool)
        pg.finish()


# ---------------------------------------------------------------------------
# 12. Airline spec deduplication
# ---------------------------------------------------------------------------

class TestAirlineSpecDedup:
    """all_specs() should not contain duplicates."""

    def test_no_duplicates(self):
        import sys
        from pathlib import Path
        bench = Path(__file__).resolve().parent.parent / "benchmarks" / "tau2-bench"
        if str(bench) not in sys.path:
            sys.path.insert(0, str(bench))
        try:
            import os
            os.environ.setdefault('TAU2_DATA_DIR',
                str(Path(__file__).resolve().parent.parent / "benchmarks" / "dependencies" / "tau2-bench" / "data"))
            from airline_specs import all_specs
            specs = all_specs()
            descs = [s.describe() for s in specs]
            assert len(descs) == len(set(descs)), (
                f"Duplicate specs found: "
                f"{[d for d in descs if descs.count(d) > 1]}"
            )
        except ImportError:
            pytest.skip("airline domain not available")


# ---------------------------------------------------------------------------
# 13. Frozen History fix for TimeTravel
# ---------------------------------------------------------------------------

class TestFrozenHistoryFix:
    """dspy.History is frozen — rewind should create new instance."""

    def test_history_replacement(self):
        import dspy
        h = dspy.History(messages=[{"role": "user", "content": "hello"}])
        # Direct assignment should fail (frozen)
        with pytest.raises(Exception):
            h.messages = []
        # Creating a new History should work
        h2 = dspy.History(messages=h.messages[:0])
        assert len(h2.messages) == 0


# ---------------------------------------------------------------------------
# 14. TimeTravel diagnosis (provenance-based, domain-agnostic)
# ---------------------------------------------------------------------------

class TestTimeTravelDiagnosis:
    """_tt_diagnose_error should extract info from trace provenance."""

    def _make_agent_stub(self, tr):
        """Create a minimal object with _tt_diagnose_error without full AgentLoop."""
        from soteria.api.agent import AgentLoop
        # AgentLoop._tt_diagnose_error only uses self.tool_registry
        class Stub:
            tool_registry = tr
        stub = Stub()
        stub._tt_diagnose_error = AgentLoop._tt_diagnose_error.__get__(stub, Stub)
        stub._tt_suggest_rewind = AgentLoop._tt_suggest_rewind.__get__(stub, Stub)
        return stub

    def test_extracts_failed_action(self):
        from soteria.system import TraceEvent, Rule

        tr = ToolRegistry()
        def my_tool(x: str, y: int) -> str:
            return ""
        tool_def_from_callable(my_tool, tr)

        stub = self._make_agent_stub(tr)

        class MockConfig:
            trace = [
                TraceEvent(
                    rule=Rule.EXEC_FAIL,
                    src_label="s0",
                    action="my_tool",
                    args=("bad_val", 42),
                    error="bad_val not found",
                    input_vars={"0": {"x_var"}, "1": {"y_var"}},
                ),
            ]

        failed_action, args_summary, provenance = stub._tt_diagnose_error(
            MockConfig(), "bad_val not found"
        )
        assert failed_action == "my_tool"
        assert "x=" in args_summary
        assert "y=" in args_summary

    def test_no_exec_fail_returns_unknown(self):
        from soteria.system import TraceEvent, Rule

        tr = ToolRegistry()
        stub = self._make_agent_stub(tr)

        class MockConfig:
            trace = [
                TraceEvent(rule=Rule.CALL, src_label="s0", dst_label="s1",
                           action="ok_action", args=("val",)),
            ]

        failed_action, _, _ = stub._tt_diagnose_error(MockConfig(), "some error")
        assert failed_action == "unknown"

    def test_provenance_traces_variables(self):
        """When input_vars maps params to variable names, provenance should
        trace them back to the producing event."""
        from soteria.system import TraceEvent, Rule

        tr = ToolRegistry()
        def tool_a(p: str) -> str:
            return ""
        tool_def_from_callable(tool_a, tr)

        stub = self._make_agent_stub(tr)

        class MockConfig:
            trace = [
                TraceEvent(
                    rule=Rule.LLM_EVAL,
                    src_label="choose",
                    dst_label="act",
                    action="$llm_eval_1",
                    provenance={"my_var": {"input1"}},
                ),
                TraceEvent(
                    rule=Rule.EXEC_FAIL,
                    src_label="act",
                    action="tool_a",
                    args=("wrong_value",),
                    error="wrong_value invalid",
                    input_vars=(frozenset({"my_var"}),),
                ),
            ]

        _, _, provenance = stub._tt_diagnose_error(MockConfig(), "wrong_value invalid")
        assert len(provenance) >= 1
        assert "my_var" in provenance[0]
        assert "choose" in provenance[0]

    def test_suggest_rewind_flags_provenance_states(self):
        """States mentioned in provenance should be flagged in suggestions."""
        from soteria.system import TraceEvent, Rule, Snapshot

        tr = ToolRegistry()
        def tool_a(p: str) -> str:
            return ""
        tool_def_from_callable(tool_a, tr)

        stub = self._make_agent_stub(tr)

        targets = [
            Snapshot(label="choose", context={}, input_queue=[], output_history=[],
                     trace_len=0, executor_history_len=0, step_index=0),
            Snapshot(label="act", context={}, input_queue=[], output_history=[],
                     trace_len=1, executor_history_len=1, step_index=1),
        ]

        provenance = [
            "  p <- variable 'my_var' was set by llm_eval at state 'choose'"
        ]

        config_trace = [
            TraceEvent(rule=Rule.LLM_EVAL, src_label="choose", dst_label="act"),
            TraceEvent(rule=Rule.EXEC_FAIL, src_label="act", action="tool_a",
                       args=("wrong",), error="wrong invalid"),
        ]

        class MockConfig:
            trace = config_trace

        suggestions = stub._tt_suggest_rewind(targets, MockConfig(), provenance)
        assert "provenance" in suggestions.get("choose", "").lower()
