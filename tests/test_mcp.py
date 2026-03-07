"""
Tests for the Anchor MCP server.

Covers:
  - Expression parser (DSL string → z3)
  - Plan builder (JSON → Anchor Plan)
  - Full workflow (register → plan → verify → invoke)
  - Guardrail rejection and postcondition halt
"""

import json
import unittest
from typing import Any

import z3

from anchor.mcp.expr_parser import parse_expr, type_str_to_sort
from anchor.mcp.plan_builder import build_datatype, build_plan, compile_contract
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
    register_datatype,
    register_tool,
    review_setup,
    start_execution,
    submit_contracts,
    submit_intervention_policy,
    submit_plan,
    submit_specs,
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

    # --- proj() tests ---

    def _gift_sort(self):
        """Build a simple GiftCard datatype sort for proj tests."""
        import dataclasses
        from anchor.api.data_model_transformer import to_z3_datatype

        @dataclasses.dataclass
        class GiftCard:
            source: str
            amount: float
            id: str

        return to_z3_datatype(GiftCard)

    def test_proj_field_extraction(self):
        """proj(payment, amount) applies the 'amount' accessor."""
        gift_sort = self._gift_sort()
        env = {"payment": gift_sort}
        expr = parse_expr("proj(payment, amount) > 0", env)
        # Verify it is a comparison; amount accessor returns Real
        self.assertTrue(z3.is_bool(expr))

    def test_proj_string_field(self):
        """proj on a string field produces a StringRef."""
        gift_sort = self._gift_sort()
        env = {"payment": gift_sort}
        expr = parse_expr("proj(payment, source) == 'gift_card'", env)
        self.assertTrue(z3.is_bool(expr))

    def test_proj_result_variable(self):
        """proj can project fields from $__result__ when it is a datatype."""
        gift_sort = self._gift_sort()
        env = {"$__result__": gift_sort}
        expr = parse_expr("proj($__result__, id) == 'abc'", env)
        self.assertTrue(z3.is_bool(expr))

    def test_proj_nested(self):
        """proj(proj(outer, inner_field), leaf_field) nests correctly."""
        import dataclasses
        from anchor.api.data_model_transformer import to_z3_datatype

        @dataclasses.dataclass
        class Inner:
            value: int

        @dataclasses.dataclass
        class Outer:
            x: int
            inner: Inner

        inner_sort = to_z3_datatype(Inner)
        outer_sort = to_z3_datatype(Outer, type_map={Inner: inner_sort})
        env = {"obj": outer_sort}
        expr = parse_expr("proj(proj(obj, inner), value) > 5", env)
        self.assertTrue(z3.is_bool(expr))

    def test_proj_z3_semantics(self):
        """proj(payment, amount) == accessor(0,1)(payment) z3-equivalent."""
        gift_sort = self._gift_sort()
        payment = z3.Const("payment", gift_sort)
        env = {"payment": gift_sort}
        expr = parse_expr("proj(payment, amount) > 0", env)
        expected = gift_sort.accessor(0, 1)(payment) > z3.RealVal(0)
        solver = z3.Solver()
        solver.add(expr != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_proj_bad_field_raises(self):
        """proj with an unknown field name raises SyntaxError."""
        gift_sort = self._gift_sort()
        env = {"payment": gift_sort}
        with self.assertRaises(SyntaxError) as ctx:
            parse_expr("proj(payment, nonexistent)", env)
        self.assertIn("nonexistent", str(ctx.exception))
        # Error message should list available fields
        self.assertIn("amount", str(ctx.exception))

    def test_proj_non_datatype_raises(self):
        """proj on a primitive-sorted variable raises SyntaxError."""
        env = {"balance": z3.IntSort()}
        with self.assertRaises(SyntaxError) as ctx:
            parse_expr("proj(balance, something)", env)
        self.assertIn("datatype", str(ctx.exception))

    def test_proj_quoted_field_raises(self):
        """proj('field') is a SyntaxError — field must be a bare identifier."""
        gift_sort = self._gift_sort()
        env = {"payment": gift_sort}
        with self.assertRaises(SyntaxError):
            parse_expr("proj(payment, 'amount')", env)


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

    def test_custom_sorts_lookup(self):
        """type_str_to_sort returns a custom sort when provided in custom_sorts."""
        import dataclasses
        from anchor.api.data_model_transformer import to_z3_datatype

        @dataclasses.dataclass
        class Widget:
            count: int

        widget_sort = to_z3_datatype(Widget)
        result = type_str_to_sort("Widget", custom_sorts={"Widget": widget_sort})
        self.assertEqual(result, widget_sort)

    def test_custom_sorts_does_not_affect_builtins(self):
        """Built-in type strings still resolve normally when custom_sorts is provided."""
        self.assertEqual(
            type_str_to_sort("int", custom_sorts={"MyType": z3.IntSort()}),
            z3.IntSort(),
        )

    def test_unknown_raises_even_with_custom_sorts(self):
        """Unknown name raises ValueError even when custom_sorts is given."""
        with self.assertRaises(ValueError):
            type_str_to_sort("missing", custom_sorts={"other": z3.IntSort()})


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

    # --- custom_sorts tests ---

    def test_build_datatype_basic(self):
        """build_datatype produces a Z3 DatatypeSortRef with correct accessors."""
        sort = build_datatype("Point", [("x", "int"), ("y", "real")])
        self.assertIsInstance(sort, z3.DatatypeSortRef)
        self.assertEqual(str(sort.constructor(0)), "mk_Point")
        self.assertEqual(sort.accessor(0, 0).range(), z3.IntSort())
        self.assertEqual(sort.accessor(0, 1).range(), z3.RealSort())

    def test_build_datatype_with_custom_sorts(self):
        """build_datatype resolves nested field types from custom_sorts."""
        inner = build_datatype("Inner", [("val", "int")])
        outer = build_datatype(
            "Outer", [("count", "int"), ("inner", "Inner")],
            custom_sorts={"Inner": inner},
        )
        self.assertEqual(outer.accessor(0, 0).range(), z3.IntSort())
        self.assertEqual(outer.accessor(0, 1).range(), inner)

    def test_compile_contract_with_custom_datatype_param(self):
        """compile_contract accepts a custom datatype as a parameter type."""
        gift_sort = build_datatype("GiftCard", [("amount", "real"), ("source", "string")])
        cdef = ContractDef(
            params=[ParamDef(name="card", type="GiftCard")],
            result_type="int",
            pre="proj(card, amount) > 0",
        )
        contract = compile_contract("process", cdef, custom_sorts={"GiftCard": gift_sort})
        self.assertEqual(len(contract.params), 1)
        self.assertFalse(z3.is_true(contract.pre))

    def test_compile_contract_with_custom_datatype_result(self):
        """compile_contract accepts a custom datatype as result_type."""
        gift_sort = build_datatype("GiftCard", [("amount", "real"), ("source", "string")])
        cdef = ContractDef(
            params=[ParamDef(name="card_id", type="string")],
            result_type="GiftCard",
            post="proj($__result__, amount) > 0",
        )
        contract = compile_contract("fetch_card", cdef, custom_sorts={"GiftCard": gift_sort})
        self.assertFalse(z3.is_true(contract.post))

    def test_build_plan_with_custom_datatype_variable(self):
        """Plan with a custom-typed variable supports proj() in guards."""
        gift_sort = build_datatype("GiftCard", [("amount", "real"), ("source", "string")])
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"card": "GiftCard"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="process",
                    args=[{"var": "card"}],
                    guard="proj(card, amount) > 0",
                ),
            ],
        )
        tools = {"process": ToolDef(name="process", description="process card")}
        plan = build_plan(plan_def, tools, custom_sorts={"GiftCard": gift_sort})
        self.assertEqual(len(plan.transitions), 1)
        # Guard is non-trivial
        self.assertFalse(z3.is_true(plan.transitions[0].guard))
        # Initial state contains the custom-typed variable
        self.assertIn(Var("card"), plan.states["q0"])

    def test_build_plan_custom_datatype_input_constraint(self):
        """Plan input_constraints with proj() over a custom-typed variable."""
        gift_sort = build_datatype("GiftCard", [("amount", "real")])
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"card": "GiftCard"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="process", args=[{"var": "card"}]),
            ],
            input_constraints={"card": "proj(card, amount) > 0"},
        )
        tools = {"process": ToolDef(name="process", description="")}
        plan = build_plan(plan_def, tools, custom_sorts={"GiftCard": gift_sort})
        self.assertIn(Var("card"), plan.input_constraints)
        self.assertFalse(z3.is_true(plan.input_constraints[Var("card")]))


# ═══════════════════════════════════════════════════════════════════════════
# Full Workflow Tests (via MCP tool functions)
# ═══════════════════════════════════════════════════════════════════════════


class TestMCPWorkflow(unittest.TestCase):
    """End-to-end tests calling MCP tool handlers directly."""

    def setUp(self):
        _reset_state()

    def test_register_tool_without_contract(self):
        data = json.loads(register_tool("greet", "Say hello", "tests.dummy_tools", "some_tool",
                                        [{"name": "name", "type": "string"}]))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["name"], "greet")
        state = _get_state()
        self.assertIn("greet", state.tools)

    def test_register_tool_with_contract(self):
        data = json.loads(register_tool(
            "add", "Add numbers", "tests.dummy_tools", "some_tool",
            parameters=[{"name": "a", "type": "int"}, {"name": "b", "type": "int"}],
            contract={
                "params": [{"name": "a", "type": "int"}, {"name": "b", "type": "int"}],
                "result_type": "int",
                "pre": "a >= 0 AND b >= 0",
                "post": "$__result__ == a + b",
            },
        ))
        self.assertEqual(data["status"], "ok")
        self.assertIsNotNone(data["contract"])
        self.assertEqual(data["callable"], "tests.dummy_tools:some_tool")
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
            data = json.loads(register_tool(
                "my_add", "Add two numbers",
                module_path=path,
                function_name="my_add",
            ))
            self.assertEqual(data["status"], "ok")
            self.assertEqual(data["name"], "my_add")
            self.assertIn(path, data["callable"])
            state = _get_state()
            self.assertIn("my_add", state.tools)
            self.assertIsNotNone(state.tools["my_add"].callable)
            self.assertEqual(state.registry.eval_action("my_add", (3, 4)), (7, None))
        finally:
            os.unlink(path)

    def test_submit_specs(self):
        data = json.loads(submit_specs([
            {"description": "Budget must be positive", "type": "constraint", "applies_to": "search"},
        ]))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["submitted"], 1)

    def test_submit_contracts(self):
        data = json.loads(submit_contracts([
            {"action": "search", "params": [{"name": "q", "type": "string"}],
             "result_type": "int", "pre": "true", "post": "$__result__ >= 0"},
        ]))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["submitted"], 1)

    def test_submit_intervention_policy(self):
        data = json.loads(submit_intervention_policy([
            {"action": "delete", "policy": "human"},
        ]))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["submitted"], 1)

    def test_review_setup(self):
        register_tool("greet", "Say hello", "tests.dummy_tools", "some_tool")
        data = json.loads(review_setup())
        self.assertIn("greet", data["tools"])

    def test_full_plan_verify_cycle(self):
        """Register tools → submit plan → verify → approve."""
        # Register tools
        register_tool(
            "do", "Do something", "tests.dummy_tools", "some_tool",
            parameters=[{"name": "x", "type": "int"}],
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
                "post": "$__result__ > 0",
            },
        )
        register_tool(
            "finish", "Finish", "tests.dummy_tools", "some_tool",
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
        data = json.loads(submit_plan(plan_json))
        self.assertEqual(data["status"], "ok")

        # Verify
        data = json.loads(verify_plan())
        self.assertTrue(data["all_passed"])

        # Approve
        data = json.loads(approve_plan())
        self.assertEqual(data["status"], "ok")

    def test_verify_before_submit_errors(self):
        data = json.loads(verify_plan())
        self.assertEqual(data["status"], "error")

    def test_approve_before_verify_errors(self):
        register_tool("do", "Do", "tests.dummy_tools", "some_tool", parameters=[{"name": "$y", "type": "int"}])
        submit_plan({
            "states": ["q0", "q1"],
            "initial_state": "q0",
            "accepting": ["q1"],
            "variables": {"$x": "int"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "do", "args": [{"var": "$x"}]},
            ],
        })
        data = json.loads(approve_plan())
        self.assertEqual(data["status"], "error")

    # --- register_datatype tests ---

    def test_register_datatype_basic(self):
        """register_datatype stores the sort and returns a confirmation message."""
        data = json.loads(register_datatype(
            "Point",
            [{"name": "x", "type": "int"}, {"name": "y", "type": "real"}],
        ))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["name"], "Point")
        self.assertEqual(data["fields"], [{"name": "x", "type": "int"}, {"name": "y", "type": "real"}])
        state = _get_state()
        self.assertIn("Point", state.custom_sorts)
        self.assertIn("Point", state.datatypes)
        sort = state.custom_sorts["Point"]
        self.assertIsInstance(sort, z3.DatatypeSortRef)
        self.assertEqual(sort.accessor(0, 0).range(), z3.IntSort())
        self.assertEqual(sort.accessor(0, 1).range(), z3.RealSort())

    def test_register_datatype_duplicate_returns_error(self):
        """Registering the same name twice returns status=error without overwriting."""
        register_datatype("Point", [{"name": "x", "type": "int"}])
        data = json.loads(register_datatype("Point", [{"name": "x", "type": "int"}]))
        self.assertEqual(data["status"], "error")
        state = _get_state()
        self.assertIn("Point", state.custom_sorts)

    def test_register_datatype_nested(self):
        """Nested datatypes resolve when the inner type is already registered."""
        register_datatype("Inner", [{"name": "val", "type": "int"}])
        data = json.loads(register_datatype(
            "Outer",
            [{"name": "count", "type": "int"}, {"name": "inner", "type": "Inner"}],
        ))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["name"], "Outer")
        state = _get_state()
        outer_sort = state.custom_sorts["Outer"]
        inner_sort = state.custom_sorts["Inner"]
        self.assertEqual(outer_sort.accessor(0, 1).range(), inner_sort)

    def test_register_datatype_unknown_field_type_returns_error(self):
        """A field with an unknown type string returns status=error."""
        data = json.loads(register_datatype("Bad", [{"name": "x", "type": "not_a_real_type"}]))
        self.assertEqual(data["status"], "error")
        state = _get_state()
        self.assertNotIn("Bad", state.custom_sorts)

    def test_register_datatype_missing_field_name_returns_error(self):
        """A field dict missing 'name' returns status=error."""
        data = json.loads(register_datatype("X", [{"type": "int"}]))
        self.assertEqual(data["status"], "error")

    def test_review_setup_shows_datatypes(self):
        """review_setup includes registered datatypes in its JSON output."""
        register_datatype("Point", [{"name": "x", "type": "int"}, {"name": "y", "type": "int"}])
        data = json.loads(review_setup())
        self.assertIn("Point", data["datatypes"])
        fields = data["datatypes"]["Point"]["fields"]
        self.assertTrue(any(f["name"] == "x" for f in fields))

    def test_register_tool_with_custom_datatype_contract(self):
        """Tool contract with a custom datatype param compiles successfully."""
        register_datatype("GiftCard", [
            {"name": "amount", "type": "real"},
            {"name": "source", "type": "string"},
        ])
        data = json.loads(register_tool(
            "process_card", "Process a gift card", "tests.dummy_tools", "some_tool",
            parameters=[{"name": "card", "type": "GiftCard"}],
            contract={
                "params": [{"name": "card", "type": "GiftCard"}],
                "result_type": "int",
                "pre": "proj(card, amount) > 0",
            },
        ))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["name"], "process_card")
        state = _get_state()
        self.assertIn("process_card", state.contracts)
        contract = state.contracts["process_card"]
        self.assertFalse(z3.is_true(contract.pre))

    def test_full_workflow_with_custom_datatype(self):
        """End-to-end: register_datatype → register_tool → submit_plan with proj guard → verify → approve."""
        register_datatype("GiftCard", [
            {"name": "amount", "type": "real"},
            {"name": "source", "type": "string"},
        ])
        register_tool(
            "process_card", "Process gift card", "tests.dummy_tools", "some_tool",
            contract={
                "params": [{"name": "card", "type": "GiftCard"}],
                "result_type": "int",
                "pre": "proj(card, amount) > 0",
            },
        )
        data = json.loads(submit_plan({
            "states": ["q0", "q1"],
            "initial_state": "q0",
            "accepting": ["q1"],
            "variables": {"card": "GiftCard"},
            "transitions": [
                {"src": "q0", "dst": "q1", "action": "process_card",
                 "args": [{"var": "card"}], "guard": "proj(card, amount) > 0"},
            ],
        }))
        self.assertEqual(data["status"], "ok")
        data = json.loads(verify_plan())
        self.assertTrue(data["all_passed"])
        data = json.loads(approve_plan())
        self.assertEqual(data["status"], "ok")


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
            "do", "Double input", "tests.not_used", "not_used",
            contract={
                "params": [{"name": "p0", "type": "int"}],
                "result_type": "int",
                "post": "$__result__ > 0",
            },
        )
        register_tool(
            "finish", "Finish", "tests.not_used", "not_used",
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
        data = json.loads(invoke("do", ["x"]))
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["transition"]["from"], "q0")
        self.assertEqual(data["transition"]["to"], "q1")

        # Invoke 'finish' with y
        data = json.loads(invoke("finish", ["y"]))
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["is_accepting"])

    def test_guardrail_wrong_action(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Try to invoke 'finish' at q0 (should be 'do')
        data = json.loads(invoke("finish", ["x"]))
        self.assertEqual(data["status"], "guardrail")

    def test_guardrail_wrong_args(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Try 'do' with wrong args (literal 42 instead of Var x)
        data = json.loads(invoke("do", [42]))
        self.assertEqual(data["status"], "guardrail")

    def test_postcondition_halt(self):
        """Tool returns value violating postcondition → HALT."""
        _reset_state()
        state = _get_state()

        # Register a tool that returns negative value
        state.registry.register("bad", lambda x: -1)

        register_tool(
            "bad", "Bad tool", "tests.not_used", "not_used",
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

        data = json.loads(invoke("bad", ["x"]))
        self.assertEqual(data["status"], "halt")

    def test_invoke_at_accepting_state(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        # Run to completion
        invoke("do", ["x"])
        invoke("finish", ["y"])

        # Try invoke at accepting state
        data = json.loads(invoke("do", ["x"]))
        self.assertEqual(data["status"], "done")

    def test_execution_status(self):
        self._setup_simple_plan()
        start_execution("test", {"x": 5})

        data = json.loads(get_execution_status())
        self.assertEqual(data["state"], "q0")
        self.assertIn("do", data["available_actions"])

        invoke("do", ["x"])
        data = json.loads(get_execution_status())
        self.assertEqual(data["state"], "q1")

    def test_start_execution_before_approve_errors(self):
        data = json.loads(start_execution("test"))
        self.assertEqual(data["status"], "error")

    def test_invoke_before_start_errors(self):
        data = json.loads(invoke("do", ["x"]))
        self.assertEqual(data["status"], "error")

    def test_exec_error_handling(self):
        """Tool raises exception → EXEC_ERROR."""
        _reset_state()
        state = _get_state()

        # Register a tool that raises
        def failing_tool(x):
            raise RuntimeError("tool crashed")
        state.registry.register("fail", failing_tool)

        register_tool("fail", "Failing tool", "tests.not_used", "not_used")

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

        data = json.loads(invoke("fail", ["x"]))
        self.assertEqual(data["status"], "exec_error")

    def test_guarded_plan_with_guard(self):
        """Plan with guard: x > 10. Invoke with x=5 should be guardrailed."""
        _reset_state()
        state = _get_state()
        state.registry.register("do", lambda x: x)

        register_tool("do", "Do", "tests.not_used", "not_used")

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
        data = json.loads(invoke("do", ["x"]))
        self.assertEqual(data["status"], "guardrail")


class TestDataModelTransformer(unittest.TestCase):
    """Tests for to_z3_datatype: correct conversion and strict typing enforcement."""

    def _make_dc(self, **fields):
        """Create a throwaway dataclass with the given field name→type mapping."""
        import dataclasses as dc
        return dc.make_dataclass("_Tmp", [(k, v) for k, v in fields.items()])

    # ------------------------------------------------------------------
    # Successful conversions
    # ------------------------------------------------------------------

    def test_primitives(self):
        import z3
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(n=int, x=float, s=str, b=bool)
        sort = to_z3_datatype(cls)
        expected = [z3.IntSort(), z3.RealSort(), z3.StringSort(), z3.BoolSort()]
        for i, exp in enumerate(expected):
            self.assertEqual(sort.accessor(0, i).range(), exp)

    def test_literal_field_maps_to_string(self):
        import z3
        from typing import Literal
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(source=Literal["gift_card"])
        sort = to_z3_datatype(cls)
        self.assertEqual(sort.accessor(0, 0).range(), z3.StringSort())

    def test_list_with_element_type(self):
        import z3
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(tags=list[str])
        sort = to_z3_datatype(cls)
        arr = sort.accessor(0, 0).range()
        self.assertEqual(arr.domain(), z3.IntSort())
        self.assertEqual(arr.range(), z3.StringSort())

    def test_dict_with_key_value_types(self):
        import z3
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(scores=dict[str, int])
        sort = to_z3_datatype(cls)
        arr = sort.accessor(0, 0).range()
        self.assertEqual(arr.domain(), z3.StringSort())
        self.assertEqual(arr.range(), z3.IntSort())

    def test_optional_field(self):
        import z3
        from typing import Optional
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(value=Optional[int])
        sort = to_z3_datatype(cls)
        self.assertEqual(sort.accessor(0, 0).range(), z3.IntSort())

    def test_nested_model_via_type_map(self):
        import z3
        import dataclasses
        from anchor.api.data_model_transformer import to_z3_datatype

        @dataclasses.dataclass
        class Inner:
            x: int

        @dataclasses.dataclass
        class Outer:
            count: int
            inner: Inner

        inner_sort = to_z3_datatype(Inner)
        outer_sort = to_z3_datatype(Outer, type_map={Inner: inner_sort})
        self.assertEqual(outer_sort.accessor(0, 0).range(), z3.IntSort())
        self.assertEqual(outer_sort.accessor(0, 1).range(), inner_sort)

    def test_constructor_name(self):
        import dataclasses
        from anchor.api.data_model_transformer import to_z3_datatype

        @dataclasses.dataclass
        class MyModel:
            x: int

        sort = to_z3_datatype(MyModel)
        self.assertEqual(str(sort.constructor(0)), "mk_MyModel")

    def test_pydantic_model(self):
        try:
            from pydantic import BaseModel, Field
        except ImportError:
            self.skipTest("pydantic not installed")
        import z3
        from typing import Literal
        from anchor.api.data_model_transformer import to_z3_datatype

        class GiftCard(BaseModel):
            source: Literal["gift_card"] = Field(description="payment type")
            amount: float = Field(description="amount")
            id: str = Field(description="card id")

        sort = to_z3_datatype(GiftCard)
        self.assertEqual(sort.accessor(0, 0).range(), z3.StringSort())  # Literal
        self.assertEqual(sort.accessor(0, 1).range(), z3.RealSort())    # float
        self.assertEqual(sort.accessor(0, 2).range(), z3.StringSort())  # str

    # ------------------------------------------------------------------
    # Strict typing enforcement — must raise TypeError
    # ------------------------------------------------------------------

    def test_bare_list_raises(self):
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(items=list)
        with self.assertRaises(TypeError) as ctx:
            to_z3_datatype(cls)
        self.assertIn("list[X]", str(ctx.exception))

    def test_bare_dict_raises(self):
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(data=dict)
        with self.assertRaises(TypeError) as ctx:
            to_z3_datatype(cls)
        self.assertIn("dict[K, V]", str(ctx.exception))

    def test_any_annotation_raises(self):
        from typing import Any
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(value=Any)
        with self.assertRaises(TypeError) as ctx:
            to_z3_datatype(cls)
        self.assertIn("Any", str(ctx.exception))

    def test_none_annotation_raises(self):
        import dataclasses
        from anchor.api.data_model_transformer import to_z3_datatype

        @dataclasses.dataclass
        class NoType:
            value: None

        with self.assertRaises(TypeError):
            to_z3_datatype(NoType)

    def test_multi_union_raises(self):
        from typing import Union
        from anchor.api.data_model_transformer import to_z3_datatype
        cls = self._make_dc(value=Union[int, str])
        with self.assertRaises(TypeError) as ctx:
            to_z3_datatype(cls)
        self.assertIn("Union", str(ctx.exception))

    def test_unknown_type_raises(self):
        from anchor.api.data_model_transformer import to_z3_datatype

        class NotAModel:
            pass

        cls = self._make_dc(x=NotAModel)
        with self.assertRaises(TypeError):
            to_z3_datatype(cls)


if __name__ == "__main__":
    unittest.main()
