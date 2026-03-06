"""
Tests for the Anchor MCP server.

Covers:
  - Expression parser (DSL string → z3)
  - Plan builder (JSON → Anchor Plan)
  - Full workflow (register → plan → verify → invoke)
  - Guardrail rejection and postcondition halt
"""

import unittest
from typing import Any

import z3

from anchor.mcp.expr_parser import parse_expr, type_str_to_sort
from anchor.mcp.plan_builder import build_plan, compile_contract
from anchor.mcp.schemas import (
    ContractDef,
    ParamDef,
    PlanDef,
    ToolDef,
    TransitionDef,
)
from anchor.mcp.server import (
    _get_state,
    _reset_state,
    approve_plan,
    get_execution_status,
    invoke,
    register_tool,
    review_setup,
    start_execution,
    submit_contracts,
    submit_intervention_policy,
    submit_plan,
    submit_specs,
    upload_policy,
    verify_plan,
)
from anchor.plan.transition import ActionContract, Var


# ═══════════════════════════════════════════════════════════════════════════
# Expression Parser Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestExprParser(unittest.TestCase):
    """Tests for the DSL → z3 expression parser."""

    def test_integer_comparison(self):
        expr = parse_expr("x > 5", {"x": z3.IntSort()})
        # x > 5
        expected = z3.Int("x") > 5
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_string_comparison(self):
        expr = parse_expr("name == 'Alice'", {"name": z3.StringSort()})
        expected = z3.String("name") == z3.StringVal("Alice")
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_boolean_and(self):
        env = {"x": z3.IntSort(), "y": z3.IntSort()}
        expr = parse_expr("x > 0 AND y < 10", env)
        x, y = z3.Int("x"), z3.Int("y")
        expected = z3.And(x > 0, y < 10)
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_boolean_or(self):
        env = {"x": z3.IntSort()}
        expr = parse_expr("x > 100 OR x < -100", env)
        x = z3.Int("x")
        expected = z3.Or(x > 100, x < -100)
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_boolean_not(self):
        env = {"x": z3.IntSort()}
        expr = parse_expr("NOT x > 0", env)
        x = z3.Int("x")
        expected = z3.Not(x > 0)
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_arithmetic(self):
        env = {"x": z3.IntSort()}
        expr = parse_expr("x + 1 > 5", env)
        x = z3.Int("x")
        expected = x + 1 > 5
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_multiplication(self):
        env = {"x": z3.IntSort()}
        expr = parse_expr("x * 2 >= 10", env)
        x = z3.Int("x")
        expected = x * 2 >= 10
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_parentheses(self):
        env = {"x": z3.IntSort(), "y": z3.IntSort()}
        expr = parse_expr("(x + y) * 2 > 0", env)
        x, y = z3.Int("x"), z3.Int("y")
        expected = (x + y) * 2 > 0
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_select_array(self):
        env = {"arr": z3.ArraySort(z3.IntSort(), z3.IntSort())}
        expr = parse_expr("select(arr, 0) > 5", env)
        arr = z3.Array("arr", z3.IntSort(), z3.IntSort())
        expected = z3.Select(arr, z3.IntVal(0)) > 5
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_select_dict(self):
        env = {"d": z3.ArraySort(z3.StringSort(), z3.IntSort())}
        expr = parse_expr("select(d, 'key') > 0", env)
        d = z3.Array("d", z3.StringSort(), z3.IntSort())
        expected = z3.Select(d, z3.StringVal("key")) > 0
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_result_variable(self):
        env = {"$__result__": z3.IntSort(), "x": z3.IntSort()}
        expr = parse_expr("$__result__ > x", env)
        result = z3.Int("$__result__")
        x = z3.Int("x")
        expected = result > x
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_boolean_literals(self):
        expr = parse_expr("true", {})
        self.assertTrue(z3.is_true(expr))
        expr = parse_expr("false", {})
        self.assertTrue(z3.is_false(expr))

    def test_nested_and_or(self):
        env = {"x": z3.IntSort(), "y": z3.IntSort()}
        expr = parse_expr("x > 0 AND y > 0 OR x < -10", env)
        x, y = z3.Int("x"), z3.Int("y")
        # AND binds tighter than OR
        expected = z3.Or(z3.And(x > 0, y > 0), x < -10)
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_unknown_variable_defaults_to_int(self):
        expr = parse_expr("unknown > 0", {})
        # Should create z3.Int("unknown") by default
        expected = z3.Int("unknown") > 0
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_syntax_error(self):
        with self.assertRaises(SyntaxError):
            parse_expr("x >", {"x": z3.IntSort()})


class TestTypeStrToSort(unittest.TestCase):
    """Test type string → z3 sort conversion."""

    def test_primitives(self):
        self.assertEqual(type_str_to_sort("int"), z3.IntSort())
        self.assertEqual(type_str_to_sort("bool"), z3.BoolSort())
        self.assertEqual(type_str_to_sort("real"), z3.RealSort())
        self.assertEqual(type_str_to_sort("string"), z3.StringSort())

    def test_arrays(self):
        self.assertEqual(
            type_str_to_sort("array_int"),
            z3.ArraySort(z3.IntSort(), z3.IntSort()),
        )

    def test_dicts(self):
        self.assertEqual(
            type_str_to_sort("dict_int"),
            z3.ArraySort(z3.StringSort(), z3.IntSort()),
        )

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            type_str_to_sort("complex128")


# ═══════════════════════════════════════════════════════════════════════════
# Contract Compilation Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestCompileContract(unittest.TestCase):

    def test_simple_contract(self):
        cdef = ContractDef(
            params=[ParamDef(name="x", type="int")],
            result_type="int",
            pre="x > 0",
            post="$__result__ >= x",
        )
        contract = compile_contract("test_action", cdef)
        self.assertEqual(len(contract.params), 1)
        self.assertFalse(z3.is_true(contract.pre))
        self.assertFalse(z3.is_true(contract.post))

        # Pre should be: x > 0
        solver = z3.Solver()
        solver.add(z3.substitute(contract.pre, (contract.params[0], z3.IntVal(5))))
        self.assertEqual(solver.check(), z3.sat)

    def test_trivial_contract(self):
        cdef = ContractDef(
            params=[ParamDef(name="x", type="int")],
            result_type="int",
        )
        contract = compile_contract("noop", cdef)
        self.assertTrue(z3.is_true(contract.pre))
        self.assertTrue(z3.is_true(contract.post))

    def test_array_contract(self):
        cdef = ContractDef(
            params=[ParamDef(name="arr", type="array_int")],
            result_type="int",
            pre="select(arr, 0) > 0",
        )
        contract = compile_contract("arr_action", cdef)
        self.assertFalse(z3.is_true(contract.pre))


# ═══════════════════════════════════════════════════════════════════════════
# Plan Builder Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestPlanBuilder(unittest.TestCase):

    def _simple_plan_def(self) -> PlanDef:
        return PlanDef(
            states=["q0", "q1", "q2"],
            initial_state="q0",
            accepting=["q2"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    update={"y": "$__result__"},
                ),
                TransitionDef(
                    src="q1", dst="q2", action="finish",
                    args=[{"var": "y"}],
                ),
            ],
        )

    def _simple_tools(self) -> dict[str, ToolDef]:
        return {
            "do": ToolDef(
                name="do", description="do something",
                contract_def=ContractDef(
                    params=[ParamDef(name="p0", type="int")],
                    result_type="int",
                    pre="p0 > 0",
                    post="$__result__ > p0",
                ),
            ),
            "finish": ToolDef(
                name="finish", description="finish",
                contract_def=ContractDef(
                    params=[ParamDef(name="p0", type="int")],
                    result_type="int",
                ),
            ),
        }

    def test_build_basic_plan(self):
        plan = build_plan(self._simple_plan_def(), self._simple_tools())
        self.assertEqual(plan.initial_states, {"q0"})
        self.assertEqual(plan.accepting, {"q2"})
        self.assertEqual(len(plan.transitions), 2)
        self.assertIn("do", plan.actions)
        self.assertIn("finish", plan.actions)

    def test_initial_state_has_vars(self):
        plan = build_plan(self._simple_plan_def(), self._simple_tools())
        q0 = plan.states["q0"]
        self.assertIn(Var("x"), q0)

    def test_contracts_compiled(self):
        plan = build_plan(self._simple_plan_def(), self._simple_tools())
        self.assertIn("do", plan.contracts)
        contract = plan.contracts["do"]
        self.assertFalse(z3.is_true(contract.pre))

    def test_transition_args(self):
        plan = build_plan(self._simple_plan_def(), self._simple_tools())
        t0 = plan.transitions[0]
        self.assertEqual(t0.args, (Var("x"),))

    def test_transition_update(self):
        plan = build_plan(self._simple_plan_def(), self._simple_tools())
        t0 = plan.transitions[0]
        self.assertIn(Var("y"), t0.update)

    def test_guard_parsing(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    guard="x > 5",
                ),
            ],
        )
        tools = {
            "do": ToolDef(name="do", description="do"),
        }
        plan = build_plan(plan_def, tools)
        t = plan.transitions[0]
        self.assertFalse(z3.is_true(t.guard))

    def test_input_constraints(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                ),
            ],
            input_constraints={"x": "x > 0"},
        )
        tools = {"do": ToolDef(name="do", description="do")}
        plan = build_plan(plan_def, tools)
        self.assertIn(Var("x"), plan.input_constraints)

    def test_literal_args(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"literal": 42}],
                ),
            ],
        )
        tools = {"do": ToolDef(name="do", description="do")}
        plan = build_plan(plan_def, tools)
        t = plan.transitions[0]
        self.assertEqual(t.args, (42,))


# ═══════════════════════════════════════════════════════════════════════════
# Full Workflow Tests (via MCP tool functions)
# ═══════════════════════════════════════════════════════════════════════════


class TestMCPWorkflow(unittest.TestCase):
    """End-to-end tests calling MCP tool handlers directly."""

    def setUp(self):
        _reset_state()

    def test_register_tool_without_contract(self):
        result = register_tool("greet", "Say hello", [{"name": "name", "type": "string"}])
        self.assertIn("greet", result)
        state = _get_state()
        self.assertIn("greet", state.tools)

    def test_register_tool_with_contract(self):
        result = register_tool(
            "add", "Add numbers",
            parameters=[{"name": "a", "type": "int"}, {"name": "b", "type": "int"}],
            contract={
                "params": [{"name": "a", "type": "int"}, {"name": "b", "type": "int"}],
                "result_type": "int",
                "pre": "a >= 0 AND b >= 0",
                "post": "$__result__ == a + b",
            },
        )
        self.assertIn("Contract:", result)
        self.assertIn("not provided", result)
        state = _get_state()
        self.assertIn("add", state.contracts)

    def test_register_tool_with_callable(self):
        import tempfile, os, textwrap
        src = textwrap.dedent("""\
            def my_add(a, b):
                return a + b
        """)
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(src)
            path = f.name
        try:
            result = register_tool(
                "my_add", "Add two numbers",
                module_path=path,
                function_name="my_add",
            )
            self.assertIn("my_add", result)
            self.assertIn(path, result)
            state = _get_state()
            self.assertIn("my_add", state.tools)
            self.assertIsNotNone(state.tools["my_add"].callable)
            self.assertEqual(state.registry.eval_action("my_add", (3, 4)), (7, None))
        finally:
            os.unlink(path)

    def test_submit_specs(self):
        result = submit_specs([
            {"description": "Budget must be positive", "type": "constraint", "applies_to": "search"},
        ])
        self.assertIn("1 Spec", result)

    def test_submit_contracts(self):
        result = submit_contracts([
            {"action": "search", "params": [{"name": "q", "type": "string"}],
             "result_type": "int", "pre": "true", "post": "$__result__ >= 0"},
        ])
        self.assertIn("1 contracts", result)

    def test_submit_intervention_policy(self):
        result = submit_intervention_policy([
            {"action": "delete", "policy": "human"},
        ])
        self.assertIn("1 Intervention", result)

    def test_review_setup(self):
        register_tool("greet", "Say hello")
        result = review_setup()
        self.assertIn("greet", result)
        self.assertIn("Registered Tools", result)

    def test_full_plan_verify_cycle(self):
        """Register tools → submit plan → verify → approve."""
        # Register tools
        register_tool(
            "do", "Do something",
            parameters=[{"name": "x", "type": "int"}],
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
                "post": "$__result__ > 0",
            },
        )
        register_tool(
            "finish", "Finish",
            parameters=[{"name": "y", "type": "int"}],
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
            },
        )

        # Submit plan
        plan_json = {
            "states": ["q0", "q1", "q2"],
            "initial_state": "q0",
            "accepting": ["q2"],
            "variables": {"x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "do",
                 "args": [{"var": "x"}], "update": {"y": "$__result__"}},
                {"src": "q1", "dst": "q2", "action": "finish",
                 "args": [{"var": "y"}]},
            ],
        }
        result = submit_plan(plan_json)
        self.assertIn("submitted", result.lower())

        # Verify
        result = verify_plan()
        self.assertIn("PASS", result)

        # Approve
        result = approve_plan()
        self.assertIn("approved", result.lower())

    def test_verify_before_submit_errors(self):
        result = verify_plan()
        self.assertIn("ERROR", result)

    def test_approve_before_verify_errors(self):
        register_tool("do", "Do")
        submit_plan({
            "states": ["q0", "q1"],
            "initial_state": "q0",
            "accepting": ["q1"],
            "variables": {"x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "do", "args": [{"var": "x"}]},
            ],
        })
        result = approve_plan()
        self.assertIn("ERROR", result)


class TestMCPExecution(unittest.TestCase):
    """Tests for guarded execution via invoke."""

    def setUp(self):
        _reset_state()

    def _setup_simple_plan(self):
        """Set up a simple q0 → q1 → q2 plan with 'do' and 'finish' tools."""
        state = _get_state()

        # Register tool callables
        state.registry.register("do", lambda x: x * 2)
        state.registry.register("finish", lambda y: y + 1)

        register_tool(
            "do", "Double input",
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
                "post": "$__result__ > 0",
            },
        )
        register_tool(
            "finish", "Finish",
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
            },
        )

        submit_plan({
            "states": ["q0", "q1", "q2"],
            "initial_state": "q0",
            "accepting": ["q2"],
            "variables": {"x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "do",
                 "args": [{"var": "x"}], "update": {"y": "$__result__"}},
                {"src": "q1", "dst": "q2", "action": "finish",
                 "args": [{"var": "y"}]},
            ],
        })
        verify_plan()
        approve_plan()

    def test_successful_execution(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Invoke 'do' with x=5
        result = invoke("do", ["x"])
        self.assertIn("OK", result)
        self.assertIn("q0 → q1", result)

        # Invoke 'finish' with y
        result = invoke("finish", ["y"])
        self.assertIn("OK", result)
        self.assertIn("ACCEPTING", result)

    def test_guardrail_wrong_action(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Try to invoke 'finish' at q0 (should be 'do')
        result = invoke("finish", ["x"])
        self.assertIn("GUARDRAIL", result)

    def test_guardrail_wrong_args(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Try 'do' with wrong args (literal 42 instead of Var x)
        result = invoke("do", [42])
        self.assertIn("GUARDRAIL", result)

    def test_postcondition_halt(self):
        """Tool returns value violating postcondition → HALT."""
        _reset_state()
        state = _get_state()

        # Register a tool that returns negative value
        state.registry.register("bad", lambda x: -1)

        register_tool(
            "bad", "Bad tool",
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
                "post": "$__result__ > 0",  # postcondition requires positive
            },
        )

        submit_plan({
            "states": ["q0", "q1"],
            "initial_state": "q0",
            "accepting": ["q1"],
            "variables": {"x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "bad",
                 "args": [{"var": "x"}]},
            ],
        })
        verify_plan()
        approve_plan()
        start_execution("test", {"x": 5})

        result = invoke("bad", ["x"])
        self.assertIn("HALT", result)

    def test_invoke_at_accepting_state(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Run to completion
        invoke("do", ["x"])
        invoke("finish", ["y"])

        # Try invoke at accepting state
        result = invoke("do", ["x"])
        self.assertIn("DONE", result)

    def test_execution_status(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        result = get_execution_status()
        self.assertIn("q0", result)
        self.assertIn("do", result)

        invoke("do", ["x"])
        result = get_execution_status()
        self.assertIn("q1", result)

    def test_start_execution_before_approve_errors(self):
        result = start_execution("test")
        self.assertIn("ERROR", result)

    def test_invoke_before_start_errors(self):
        result = invoke("do", ["x"])
        self.assertIn("ERROR", result)

    def test_exec_error_handling(self):
        """Tool raises exception → EXEC_ERROR."""
        _reset_state()
        state = _get_state()

        # Register a tool that raises
        def failing_tool(x):
            raise RuntimeError("tool crashed")
        state.registry.register("fail", failing_tool)

        register_tool("fail", "Failing tool")

        submit_plan({
            "states": ["q0", "q1"],
            "initial_state": "q0",
            "accepting": ["q1"],
            "variables": {"x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "fail",
                 "args": [{"var": "x"}]},
            ],
        })
        verify_plan()
        approve_plan()
        start_execution("test", {"x": 5})

        result = invoke("fail", ["x"])
        self.assertIn("EXEC_ERROR", result)

    def test_guarded_plan_with_guard(self):
        """Plan with guard: x > 10. Invoke with x=5 should be guardrailed."""
        _reset_state()
        state = _get_state()
        state.registry.register("do", lambda x: x)

        register_tool("do", "Do")

        submit_plan({
            "states": ["q0", "q1"],
            "initial_state": "q0",
            "accepting": ["q1"],
            "variables": {"x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "do",
                 "args": [{"var": "x"}], "guard": "x > 10"},
            ],
        })
        verify_plan()
        approve_plan()
        start_execution("test", {"x": 5})

        # Guard x > 10 not satisfied when x=5
        result = invoke("do", ["x"])
        self.assertIn("GUARDRAIL", result)


if __name__ == "__main__":
    unittest.main()
