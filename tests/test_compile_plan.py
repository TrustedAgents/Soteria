"""Tests for anchor.api.utils.compile_plan.

Covers:
- Basic linear plans
- Guards parsed from DSL strings
- Updates with $__result__ and DSL expressions
- Contracts with pre/post conditions
- Input constraints
- Multi-hop type propagation
- Diamond-shaped plans (convergent paths)
- Plans with cycles / back-edges (fixpoint convergence)
- Custom datatype sorts (proj expressions)
- Array and dict variable types
- Error cases (unparsable guards, missing variables)
"""

import unittest

import z3

from anchor.api.utils import compile_plan
from anchor.mcp.schemas import (
    ContractDef,
    ParamDef,
    PlanDef,
    ToolDef,
    TransitionDef,
)
from anchor.plan.transition import Var


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tool(
    name: str,
    params: list[tuple[str, str]],
    result_type: str = "int",
    pre: str | None = None,
    post: str | None = None,
) -> ToolDef:
    """Shorthand for building a ToolDef with a ContractDef."""
    pdefs = [ParamDef(name=p, type=t) for p, t in params]
    return ToolDef(
        name=name,
        description=name,
        parameters=pdefs,
        contract_def=ContractDef(
            params=pdefs,
            result_type=result_type,
            pre=pre or "true",
            post=post or "true",
        ),
    )


# ===========================================================================
# 1. Basic linear plan (q0 → q1)
# ===========================================================================

class TestBasicLinearPlan(unittest.TestCase):
    """Simplest possible plan: one transition, no guards, no updates."""

    def test_basic_structure(self):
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
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        self.assertEqual(plan.initial_label, "q0")
        self.assertIn("q1", plan.accepting)
        self.assertEqual(len(plan.transitions), 1)
        self.assertEqual(plan.transitions[0].src, "q0")
        self.assertEqual(plan.transitions[0].dst, "q1")
        self.assertEqual(plan.transitions[0].action, "do")

    def test_variable_sorts_resolved(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int", "s": "string", "r": "real", "b": "bool"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="do",
                              args=[{"var": "x"}]),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        # Initial state should contain z3 constants with correct sorts
        q0 = plan.states["q0"]
        vars_by_name = {v.name: v for v in q0}
        self.assertEqual(q0[vars_by_name["x"]].sort(), z3.IntSort())
        self.assertEqual(q0[vars_by_name["s"]].sort(), z3.StringSort())
        self.assertEqual(q0[vars_by_name["r"]].sort(), z3.RealSort())
        self.assertEqual(q0[vars_by_name["b"]].sort(), z3.BoolSort())

    def test_literal_arg(self):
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
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})
        self.assertEqual(plan.transitions[0].args, (42,))

    def test_var_arg_is_var_object(self):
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
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})
        self.assertEqual(plan.transitions[0].args, (Var("x"),))


# ===========================================================================
# 2. Guards
# ===========================================================================

class TestGuards(unittest.TestCase):
    """Guards parsed from DSL strings into z3 BoolRef expressions."""

    def test_simple_guard(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    guard="x > 0",
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        guard = plan.transitions[0].guard
        self.assertIsInstance(guard, z3.BoolRef)
        # Verify: substituting x=5 makes guard true
        x = z3.Int("x")
        result = z3.simplify(z3.substitute(guard, (x, z3.IntVal(5))))
        self.assertTrue(z3.is_true(result))
        # x=-1 makes guard false
        result_neg = z3.simplify(z3.substitute(guard, (x, z3.IntVal(-1))))
        self.assertTrue(z3.is_false(result_neg))

    def test_compound_guard(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    guard="x > 0 AND y < 100",
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        guard = plan.transitions[0].guard
        self.assertIsInstance(guard, z3.BoolRef)
        x, y = z3.Int("x"), z3.Int("y")
        result = z3.simplify(z3.substitute(guard, (x, z3.IntVal(5)), (y, z3.IntVal(50))))
        self.assertTrue(z3.is_true(result))

    def test_no_guard_defaults_to_true(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="do",
                              args=[{"var": "x"}]),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})
        self.assertTrue(z3.is_true(plan.transitions[0].guard))


# ===========================================================================
# 3. Updates with $__result__ and DSL expressions
# ===========================================================================

class TestUpdates(unittest.TestCase):

    def test_result_update(self):
        """$__result__ in update maps to the contract's result z3 constant."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    update={"y": "$__result__"},
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")], result_type="int",
                          post="$__result__ > p")
        plan = compile_plan(plan_def, {"do": tool})

        t = plan.transitions[0]
        self.assertIn(Var("y"), t.update)
        # The update expression should be the contract result constant
        update_expr = t.update[Var("y")]
        self.assertEqual(str(update_expr), "$__result__")

    def test_dsl_expression_update(self):
        """Update with a DSL arithmetic expression."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    update={"y": "x + 1"},
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        t = plan.transitions[0]
        update_expr = t.update[Var("y")]
        # y should be set to x + 1
        x = z3.Int("x")
        result = z3.simplify(z3.substitute(update_expr, (x, z3.IntVal(10))))
        self.assertEqual(result.as_long(), 11)


# ===========================================================================
# 4. Contracts
# ===========================================================================

class TestContracts(unittest.TestCase):
    """Contracts compiled from ContractDef DSL strings into ActionContract."""

    def test_contract_compiled(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="withdraw",
                              args=[{"var": "x"}]),
            ],
        )
        tool = _make_tool("withdraw", [("amount", "int")],
                          result_type="int",
                          pre="amount > 0",
                          post="$__result__ >= 0")
        plan = compile_plan(plan_def, {"withdraw": tool})

        self.assertIn("withdraw", plan.contracts)
        contract = plan.contracts["withdraw"]
        self.assertEqual(len(contract.params), 1)
        # Pre: amount > 0
        self.assertFalse(z3.is_true(contract.pre))
        # Post: $__result__ >= 0
        self.assertFalse(z3.is_true(contract.post))

    def test_placeholder_contract(self):
        """Tool with no pre/post gets a True/True contract."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="noop",
                              args=[{"var": "x"}]),
            ],
        )
        tool = _make_tool("noop", [("p", "int")])
        plan = compile_plan(plan_def, {"noop": tool})

        contract = plan.contracts["noop"]
        self.assertTrue(z3.is_true(contract.pre))
        self.assertTrue(z3.is_true(contract.post))


# ===========================================================================
# 5. Input constraints
# ===========================================================================

class TestInputConstraints(unittest.TestCase):

    def test_input_constraint_parsed(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="do",
                              args=[{"var": "x"}]),
            ],
            input_constraints={"x": "x > 0"},
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        self.assertIn(Var("x"), plan.input_constraints)
        constraint = plan.input_constraints[Var("x")]
        self.assertIsInstance(constraint, z3.BoolRef)
        x = z3.Int("x")
        result = z3.simplify(z3.substitute(constraint, (x, z3.IntVal(5))))
        self.assertTrue(z3.is_true(result))

    def test_multiple_input_constraints(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="do",
                              args=[{"var": "x"}]),
            ],
            input_constraints={"x": "x > 0", "y": "y <= 10"},
        )
        tool = _make_tool("do", [("p", "int")])
        plan = compile_plan(plan_def, {"do": tool})

        self.assertIn(Var("x"), plan.input_constraints)
        self.assertIn(Var("y"), plan.input_constraints)


# ===========================================================================
# 6. Multi-hop type propagation
# ===========================================================================

class TestMultiHopTypePropagation(unittest.TestCase):
    """Type context flows through chains of transitions.

    This tests the iterative BFS in compile_plan that parses DSL strings
    only once the type context at a state is available.
    """

    def test_three_state_chain(self):
        """q0 → q1 → q2 with guards at each hop requiring propagated types."""
        plan_def = PlanDef(
            states=["q0", "q1", "q2"],
            initial_state="q0",
            accepting=["q2"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="step1",
                    args=[{"var": "x"}],
                    guard="x > 0",
                    update={"y": "x + 1"},
                ),
                TransitionDef(
                    src="q1", dst="q2", action="step2",
                    args=[{"var": "y"}],
                    guard="y > 1",
                ),
            ],
        )
        tool1 = _make_tool("step1", [("p", "int")])
        tool2 = _make_tool("step2", [("p", "int")])
        plan = compile_plan(plan_def, {"step1": tool1, "step2": tool2})

        # Guard at q1→q2 references 'y' which must have been propagated
        guard2 = plan.transitions[1].guard
        self.assertIsInstance(guard2, z3.BoolRef)
        y = z3.Int("y")
        self.assertTrue(z3.is_true(z3.simplify(
            z3.substitute(guard2, (y, z3.IntVal(5))))))

    def test_four_state_chain_with_cumulative_context(self):
        """q0 → q1 → q2 → q3: each hop's guard references variables
        introduced in prior transitions' updates."""
        plan_def = PlanDef(
            states=["q0", "q1", "q2", "q3"],
            initial_state="q0",
            accepting=["q3"],
            variables={"a": "int", "b": "int", "c": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="f",
                              args=[{"var": "a"}],
                              update={"b": "a + 10"}),
                TransitionDef(src="q1", dst="q2", action="g",
                              args=[{"var": "b"}],
                              guard="b > 5",
                              update={"c": "b * 2"}),
                TransitionDef(src="q2", dst="q3", action="h",
                              args=[{"var": "c"}],
                              guard="c > 20"),
            ],
        )
        tools = {
            "f": _make_tool("f", [("p", "int")]),
            "g": _make_tool("g", [("p", "int")]),
            "h": _make_tool("h", [("p", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        # All guards should be parsed (no ValueError from sanity check)
        for t in plan.transitions:
            self.assertIsInstance(t.guard, z3.BoolRef)
        # All updates should be parsed
        for t in plan.transitions:
            for var, expr in t.update.items():
                self.assertIsInstance(expr, z3.ExprRef)


# ===========================================================================
# 7. Diamond-shaped plan
# ===========================================================================

class TestDiamondPlan(unittest.TestCase):
    """Plan with two paths from q0 that converge at q2.

        q0 → q1a → q2
        q0 → q1b → q2
    """

    def test_diamond_structure(self):
        plan_def = PlanDef(
            states=["q0", "q1a", "q1b", "q2"],
            initial_state="q0",
            accepting=["q2"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1a", action="path_a",
                    args=[{"var": "x"}],
                    guard="x > 0",
                    update={"y": "$__result__"},
                ),
                TransitionDef(
                    src="q0", dst="q1b", action="path_b",
                    args=[{"var": "x"}],
                    guard="x <= 0",
                    update={"y": "$__result__"},
                ),
                TransitionDef(
                    src="q1a", dst="q2", action="merge",
                    args=[{"var": "y"}],
                    guard="y > 0",
                ),
                TransitionDef(
                    src="q1b", dst="q2", action="merge",
                    args=[{"var": "y"}],
                    guard="y >= 0",
                ),
            ],
        )
        tools = {
            "path_a": _make_tool("path_a", [("p", "int")], post="$__result__ > 0"),
            "path_b": _make_tool("path_b", [("p", "int")], post="$__result__ >= 0"),
            "merge": _make_tool("merge", [("p", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        self.assertEqual(len(plan.transitions), 4)
        # Guards at convergence states should be parsed
        merge_transitions = [t for t in plan.transitions if t.action == "merge"]
        self.assertEqual(len(merge_transitions), 2)
        for t in merge_transitions:
            self.assertIsInstance(t.guard, z3.BoolRef)
            self.assertFalse(z3.is_true(t.guard))  # non-trivial guard

    def test_diamond_with_mutually_exclusive_guards(self):
        """Both branches of the diamond should have their guards parsed."""
        plan_def = PlanDef(
            states=["q0", "qA", "qB", "q_end"],
            initial_state="q0",
            accepting=["q_end"],
            variables={"balance": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="qA", action="approve",
                    args=[{"var": "balance"}],
                    guard="balance >= 100",
                ),
                TransitionDef(
                    src="q0", dst="qB", action="reject",
                    args=[{"var": "balance"}],
                    guard="balance < 100",
                ),
                TransitionDef(
                    src="qA", dst="q_end", action="finalize",
                    args=[{"var": "balance"}],
                ),
                TransitionDef(
                    src="qB", dst="q_end", action="finalize",
                    args=[{"var": "balance"}],
                ),
            ],
        )
        tools = {
            "approve": _make_tool("approve", [("b", "int")]),
            "reject": _make_tool("reject", [("b", "int")]),
            "finalize": _make_tool("finalize", [("b", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        guards = [t.guard for t in plan.transitions if t.src == "q0"]
        self.assertEqual(len(guards), 2)
        # Verify mutual exclusion: balance >= 100 AND balance < 100 is unsat
        solver = z3.Solver()
        solver.add(z3.And(*guards))
        self.assertEqual(solver.check(), z3.unsat)


# ===========================================================================
# 8. Plans with cycles / back-edges
# ===========================================================================

class TestCyclicPlan(unittest.TestCase):
    """Plans with back-edges test iterative fixpoint convergence."""

    def test_simple_retry_loop(self):
        """q0 → q1 → q0 (retry) or q1 → q2 (accept).

        Type context must propagate back through the cycle.
        """
        plan_def = PlanDef(
            states=["q0", "q1", "q2"],
            initial_state="q0",
            accepting=["q2"],
            variables={"attempt": "int", "result": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="try_action",
                    args=[{"var": "attempt"}],
                    update={"result": "$__result__"},
                ),
                TransitionDef(
                    src="q1", dst="q0", action="retry",
                    args=[{"var": "attempt"}],
                    guard="result < 0",
                    update={"attempt": "attempt + 1"},
                ),
                TransitionDef(
                    src="q1", dst="q2", action="accept",
                    args=[{"var": "result"}],
                    guard="result >= 0",
                ),
            ],
        )
        tools = {
            "try_action": _make_tool("try_action", [("n", "int")]),
            "retry": _make_tool("retry", [("n", "int")]),
            "accept": _make_tool("accept", [("r", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        # All transitions should have parsed guards
        for t in plan.transitions:
            self.assertIsInstance(t.guard, z3.BoolRef)

        # Back-edge update: attempt = attempt + 1
        retry_t = [t for t in plan.transitions if t.action == "retry"][0]
        self.assertIn(Var("attempt"), retry_t.update)

    def test_self_loop(self):
        """q0 → q0 (self-loop) with guard and update."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"counter": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q0", action="increment",
                    args=[{"var": "counter"}],
                    guard="counter < 10",
                    update={"counter": "counter + 1"},
                ),
                TransitionDef(
                    src="q0", dst="q1", action="done",
                    args=[{"var": "counter"}],
                    guard="counter >= 10",
                ),
            ],
        )
        tools = {
            "increment": _make_tool("increment", [("c", "int")]),
            "done": _make_tool("done", [("c", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        inc_t = [t for t in plan.transitions if t.action == "increment"][0]
        self.assertEqual(inc_t.src, "q0")
        self.assertEqual(inc_t.dst, "q0")
        self.assertIn(Var("counter"), inc_t.update)


# ===========================================================================
# 9. Custom datatype sorts
# ===========================================================================

class TestCustomDatatypeSorts(unittest.TestCase):

    def _make_gift_card_sort(self) -> z3.DatatypeSortRef:
        dt = z3.Datatype("GiftCard")
        dt.declare("mk_GiftCard",
                    ("source", z3.StringSort()),
                    ("amount", z3.RealSort()))
        return dt.create()

    def test_custom_sort_in_variables(self):
        gift_sort = self._make_gift_card_sort()
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"card": "GiftCard", "total": "real"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="redeem",
                    args=[{"var": "card"}],
                    update={"total": "$__result__"},
                ),
            ],
        )
        tool = _make_tool("redeem", [("c", "GiftCard")], result_type="real")
        plan = compile_plan(
            plan_def, {"redeem": tool},
            custom_sorts={"GiftCard": gift_sort},
        )

        q0 = plan.states["q0"]
        card_var = Var("card")
        self.assertIn(card_var, q0)
        # The sort of the card variable should be the GiftCard datatype
        self.assertEqual(q0[card_var].sort(), gift_sort)

    def test_custom_sort_in_guard_with_proj(self):
        """Guard referencing a field of a custom datatype via proj()."""
        gift_sort = self._make_gift_card_sort()
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"card": "GiftCard"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="redeem",
                    args=[{"var": "card"}],
                    guard="proj(card, amount) > 0.0",
                ),
            ],
        )
        tool = _make_tool("redeem", [("c", "GiftCard")], result_type="real")
        plan = compile_plan(
            plan_def, {"redeem": tool},
            custom_sorts={"GiftCard": gift_sort},
        )

        guard = plan.transitions[0].guard
        self.assertIsInstance(guard, z3.BoolRef)

    def test_custom_sort_contract_params(self):
        """Contract with custom datatype parameters."""
        gift_sort = self._make_gift_card_sort()
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"card": "GiftCard", "balance": "real"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="redeem",
                    args=[{"var": "card"}],
                    update={"balance": "$__result__"},
                ),
            ],
        )
        tool = ToolDef(
            name="redeem",
            description="redeem a gift card",
            parameters=[ParamDef(name="c", type="GiftCard")],
            contract_def=ContractDef(
                params=[ParamDef(name="c", type="GiftCard")],
                result_type="real",
                pre="true",
                post="$__result__ >= 0.0",
            ),
        )
        plan = compile_plan(
            plan_def, {"redeem": tool},
            custom_sorts={"GiftCard": gift_sort},
        )
        contract = plan.contracts["redeem"]
        self.assertEqual(len(contract.params), 1)
        self.assertEqual(contract.params[0].sort(), gift_sort)


# ===========================================================================
# 10. Array and dict variable types
# ===========================================================================

class TestArrayDictPlan(unittest.TestCase):

    def test_array_variable(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"items": "array_int", "n": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="process",
                    args=[{"var": "items"}],
                    guard="select(items, 0) > 0",
                ),
            ],
        )
        tool = _make_tool("process", [("arr", "array_int")])
        plan = compile_plan(plan_def, {"process": tool})

        guard = plan.transitions[0].guard
        self.assertIsInstance(guard, z3.BoolRef)

    def test_dict_variable_with_select(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"config": "dict_int", "x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="read",
                    args=[{"var": "config"}],
                    guard="select(config, 'limit') > 0",
                ),
            ],
        )
        tool = _make_tool("read", [("d", "dict_int")])
        plan = compile_plan(plan_def, {"read": tool})

        guard = plan.transitions[0].guard
        self.assertIsInstance(guard, z3.BoolRef)


# ===========================================================================
# 11. Error cases
# ===========================================================================

class TestErrorCases(unittest.TestCase):

    def test_unparsable_guard_raises(self):
        """Guard referencing an unknown variable should raise ValueError."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    guard="unknown_var > 0",
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        with self.assertRaises((ValueError, SyntaxError)):
            compile_plan(plan_def, {"do": tool})

    def test_unparsable_update_raises(self):
        """Update referencing an unknown variable should raise ValueError."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}],
                    update={"x": "nonexistent + 1"},
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        with self.assertRaises((ValueError, SyntaxError)):
            compile_plan(plan_def, {"do": tool})

    def test_invalid_arg_dict_raises(self):
        """Arg dict with neither 'var' nor 'literal' should raise."""
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"bad_key": "whoops"}],
                ),
            ],
        )
        tool = _make_tool("do", [("p", "int")])
        with self.assertRaises(ValueError):
            compile_plan(plan_def, {"do": tool})


# ===========================================================================
# 12. Non-trivial integration tests
# ===========================================================================

class TestBankingWorkflow(unittest.TestCase):
    """End-to-end test modeling a realistic banking withdrawal workflow.

    States: start → validate → execute → done
    Guards: balance checks, amount validation
    Updates: balance modified by withdrawal
    Contracts: withdraw has pre/post conditions
    Input constraints: initial balance is positive
    """

    def test_full_workflow(self):
        plan_def = PlanDef(
            states=["start", "validated", "executed", "done"],
            initial_state="start",
            accepting=["done"],
            variables={"balance": "int", "amount": "int", "new_balance": "int"},
            transitions=[
                TransitionDef(
                    src="start", dst="validated", action="validate",
                    args=[{"var": "amount"}, {"var": "balance"}],
                    guard="amount > 0 AND amount <= balance",
                ),
                TransitionDef(
                    src="validated", dst="executed", action="withdraw",
                    args=[{"var": "amount"}],
                    update={"new_balance": "$__result__"},
                ),
                TransitionDef(
                    src="executed", dst="done", action="confirm",
                    args=[{"var": "new_balance"}],
                    guard="new_balance >= 0",
                ),
            ],
            input_constraints={
                "balance": "balance > 0",
                "amount": "amount > 0",
            },
        )
        tools = {
            "validate": _make_tool("validate",
                                    [("amt", "int"), ("bal", "int")],
                                    pre="amt > 0 AND amt <= bal"),
            "withdraw": _make_tool("withdraw",
                                    [("amt", "int")],
                                    result_type="int",
                                    pre="amt > 0",
                                    post="$__result__ >= 0"),
            "confirm": _make_tool("confirm",
                                   [("nb", "int")],
                                   pre="nb >= 0"),
        }
        plan = compile_plan(plan_def, tools)

        # Structure
        self.assertEqual(len(plan.transitions), 3)
        self.assertEqual(plan.initial_label, "start")
        self.assertIn("done", plan.accepting)

        # Contracts
        self.assertIn("withdraw", plan.contracts)
        wc = plan.contracts["withdraw"]
        # Pre: amt > 0
        self.assertFalse(z3.is_true(wc.pre))
        # Post: $__result__ >= 0
        self.assertFalse(z3.is_true(wc.post))

        # Input constraints
        self.assertEqual(len(plan.input_constraints), 2)

        # Guards
        validate_t = plan.transitions[0]
        self.assertFalse(z3.is_true(validate_t.guard))
        confirm_t = plan.transitions[2]
        self.assertFalse(z3.is_true(confirm_t.guard))

        # Updates
        withdraw_t = plan.transitions[1]
        self.assertIn(Var("new_balance"), withdraw_t.update)

        # Value summaries should work on the compiled plan
        plan.populate_value_summaries()
        done_state = plan.states["done"]
        # new_balance should be in the done state
        self.assertIn(Var("new_balance"), done_state)


class TestMultiToolConvergence(unittest.TestCase):
    """Non-trivial test: multiple tools with different type signatures
    whose results flow into a single convergence state.

        q0 → q1 (search: returns real)
        q0 → q2 (lookup: returns int)
        q1, q2 → q3 (finalize)

    Tests that type propagation correctly handles heterogeneous updates.
    """

    def test_converging_different_result_types(self):
        plan_def = PlanDef(
            states=["q0", "q_search", "q_lookup", "q_final"],
            initial_state="q0",
            accepting=["q_final"],
            variables={"query": "string", "price": "real", "count": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q_search", action="search",
                    args=[{"var": "query"}],
                    update={"price": "$__result__"},
                ),
                TransitionDef(
                    src="q0", dst="q_lookup", action="lookup",
                    args=[{"var": "query"}],
                    update={"count": "$__result__"},
                ),
                TransitionDef(
                    src="q_search", dst="q_final", action="finalize",
                    args=[{"var": "price"}],
                    guard="price > 0.0",
                ),
                TransitionDef(
                    src="q_lookup", dst="q_final", action="finalize",
                    args=[{"var": "count"}],
                    guard="count > 0",
                ),
            ],
        )
        tools = {
            "search": _make_tool("search", [("q", "string")],
                                 result_type="real",
                                 post="$__result__ > 0.0"),
            "lookup": _make_tool("lookup", [("q", "string")],
                                 result_type="int",
                                 post="$__result__ >= 0"),
            "finalize": _make_tool("finalize", [("val", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        # price update should reference the search contract result
        search_t = [t for t in plan.transitions if t.action == "search"][0]
        self.assertIn(Var("price"), search_t.update)

        # count update should reference the lookup contract result
        lookup_t = [t for t in plan.transitions if t.action == "lookup"][0]
        self.assertIn(Var("count"), lookup_t.update)

        # Guards at convergence should be parsed
        final_ts = [t for t in plan.transitions if t.dst == "q_final"]
        for t in final_ts:
            self.assertFalse(z3.is_true(t.guard))


class TestComplexCycleWithMultipleVariables(unittest.TestCase):
    """Non-trivial cyclic plan with multiple variables updated at different
    points in the cycle.

        q0 → q1 (init: sets a, b)
        q1 → q2 (compute: uses a, updates c)
        q2 → q1 (retry: updates a based on c, if c < threshold)
        q2 → q3 (accept: if c >= threshold)

    Tests:
    - Variables introduced by updates propagate through back-edges
    - Guards on back-edges parsed correctly after type propagation
    - Multi-variable updates across cycle iterations
    """

    def test_cycle_with_variable_introduction(self):
        plan_def = PlanDef(
            states=["q0", "q1", "q2", "q3"],
            initial_state="q0",
            accepting=["q3"],
            variables={"a": "int", "b": "int", "c": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="init",
                    args=[{"literal": 0}],
                    update={"a": "1", "b": "10"},
                ),
                TransitionDef(
                    src="q1", dst="q2", action="compute",
                    args=[{"var": "a"}, {"var": "b"}],
                    update={"c": "$__result__"},
                ),
                TransitionDef(
                    src="q2", dst="q1", action="retry",
                    args=[{"var": "c"}],
                    guard="c < 100",
                    update={"a": "a + c"},
                ),
                TransitionDef(
                    src="q2", dst="q3", action="accept",
                    args=[{"var": "c"}],
                    guard="c >= 100",
                ),
            ],
        )
        tools = {
            "init": _make_tool("init", [("seed", "int")]),
            "compute": _make_tool("compute", [("x", "int"), ("y", "int")],
                                   post="$__result__ >= 0"),
            "retry": _make_tool("retry", [("prev", "int")]),
            "accept": _make_tool("accept", [("val", "int")]),
        }
        plan = compile_plan(plan_def, tools)

        # All transitions parsed
        self.assertEqual(len(plan.transitions), 4)

        # Back-edge guard: c < 100
        retry_t = [t for t in plan.transitions if t.action == "retry"][0]
        c = z3.Int("c")
        result = z3.simplify(z3.substitute(retry_t.guard, (c, z3.IntVal(50))))
        self.assertTrue(z3.is_true(result))
        result_fail = z3.simplify(z3.substitute(retry_t.guard, (c, z3.IntVal(200))))
        self.assertTrue(z3.is_false(result_fail))

        # Back-edge update: a = a + c
        self.assertIn(Var("a"), retry_t.update)

        # Forward guard: c >= 100
        accept_t = [t for t in plan.transitions if t.action == "accept"][0]
        result = z3.simplify(z3.substitute(accept_t.guard, (c, z3.IntVal(100))))
        self.assertTrue(z3.is_true(result))


class TestPopulateValueSummariesAfterCompile(unittest.TestCase):
    """Verify that compile_plan produces a Plan that is compatible
    with populate_value_summaries (the downstream consumer)."""

    def test_compiled_plan_summaries(self):
        plan_def = PlanDef(
            states=["q0", "q1", "q2"],
            initial_state="q0",
            accepting=["q2"],
            variables={"x": "int", "y": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="double",
                    args=[{"var": "x"}],
                    update={"y": "$__result__"},
                ),
                TransitionDef(
                    src="q1", dst="q2", action="check",
                    args=[{"var": "y"}],
                    guard="y > 0",
                ),
            ],
        )
        tools = {
            "double": _make_tool("double", [("n", "int")],
                                  post="$__result__ == n * 2"),
            "check": _make_tool("check", [("v", "int")]),
        }
        plan = compile_plan(plan_def, tools)
        plan.populate_value_summaries()

        # After populate, q1 should have y with a postcondition summary
        q1 = plan.states["q1"]
        self.assertIn(Var("y"), q1)
        # And x should be carried forward
        self.assertIn(Var("x"), q1)

        # q2 should also have both variables
        q2 = plan.states["q2"]
        self.assertIn(Var("x"), q2)
        self.assertIn(Var("y"), q2)

    def test_compiled_plan_with_input_constraints_and_summaries(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="inc",
                    args=[{"var": "x"}],
                    update={"x": "$__result__"},
                ),
            ],
            input_constraints={"x": "x >= 0 AND x < 100"},
        )
        tool = _make_tool("inc", [("n", "int")], post="$__result__ == n + 1")
        plan = compile_plan(plan_def, {"inc": tool})
        plan.populate_value_summaries()

        # q0 should use the input constraint, not default x == x
        q0 = plan.states["q0"]
        x_var = Var("x")
        self.assertIn(x_var, q0)
        summary = q0[x_var]
        # Should be the parsed constraint: x >= 0 AND x < 100
        x_z3 = z3.Int("x")
        # x=50 should satisfy
        s = z3.Solver()
        s.add(z3.Not(z3.substitute(summary, (x_z3, z3.IntVal(50)))))
        self.assertEqual(s.check(), z3.unsat)  # 50 satisfies constraint


class TestMixedArgTypes(unittest.TestCase):
    """Test transitions with a mix of var and literal arguments."""

    def test_mixed_var_literal_args(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="do",
                    args=[{"var": "x"}, {"literal": 42}, {"literal": "hello"}],
                ),
            ],
        )
        tool = _make_tool("do", [("a", "int"), ("b", "int"), ("c", "string")])
        plan = compile_plan(plan_def, {"do": tool})
        args = plan.transitions[0].args
        self.assertEqual(args, (Var("x"), 42, "hello"))


class TestMultipleActionsFromSameState(unittest.TestCase):
    """Plan with multiple outgoing transitions from the same state,
    each with different actions, guards, and updates."""

    def test_branching_with_different_actions(self):
        plan_def = PlanDef(
            states=["q0", "q_high", "q_med", "q_low", "q_end"],
            initial_state="q0",
            accepting=["q_end"],
            variables={"score": "int", "label": "string"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q_high", action="classify_high",
                    args=[{"var": "score"}],
                    guard="score >= 90",
                    update={"label": "'A'"},
                ),
                TransitionDef(
                    src="q0", dst="q_med", action="classify_med",
                    args=[{"var": "score"}],
                    guard="score >= 60 AND score < 90",
                    update={"label": "'B'"},
                ),
                TransitionDef(
                    src="q0", dst="q_low", action="classify_low",
                    args=[{"var": "score"}],
                    guard="score < 60",
                    update={"label": "'C'"},
                ),
                TransitionDef(
                    src="q_high", dst="q_end", action="report",
                    args=[{"var": "label"}],
                ),
                TransitionDef(
                    src="q_med", dst="q_end", action="report",
                    args=[{"var": "label"}],
                ),
                TransitionDef(
                    src="q_low", dst="q_end", action="report",
                    args=[{"var": "label"}],
                ),
            ],
        )
        tools = {
            "classify_high": _make_tool("classify_high", [("s", "int")]),
            "classify_med": _make_tool("classify_med", [("s", "int")]),
            "classify_low": _make_tool("classify_low", [("s", "int")]),
            "report": _make_tool("report", [("l", "string")]),
        }
        plan = compile_plan(plan_def, tools)

        # 6 transitions total
        self.assertEqual(len(plan.transitions), 6)

        # 3 outgoing from q0
        from_q0 = plan.transitions_from("q0")
        self.assertEqual(len(from_q0), 3)

        # All guards should be non-trivial
        for t in from_q0:
            self.assertFalse(z3.is_true(t.guard))

        # Update labels should be string literals
        for t in from_q0:
            self.assertIn(Var("label"), t.update)

        # The three classification guards should cover the entire integer range
        # score >= 90 OR (score >= 60 AND score < 90) OR score < 60 ≡ True
        guards = [t.guard for t in from_q0]
        solver = z3.Solver()
        solver.add(z3.Not(z3.Or(*guards)))
        self.assertEqual(solver.check(), z3.unsat)


class TestNoContractTool(unittest.TestCase):
    """Tool with contract_def=None should not appear in plan.contracts."""

    def test_tool_without_contract(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="q0", dst="q1", action="noop",
                              args=[{"var": "x"}]),
            ],
        )
        tool = ToolDef(
            name="noop",
            description="no-op",
            parameters=[ParamDef(name="p", type="int")],
            contract_def=None,
        )
        plan = compile_plan(plan_def, {"noop": tool})
        self.assertNotIn("noop", plan.contracts)


class TestStringVariablesInGuards(unittest.TestCase):
    """Guards with string comparisons."""

    def test_string_equality_guard(self):
        plan_def = PlanDef(
            states=["q0", "q1"],
            initial_state="q0",
            accepting=["q1"],
            variables={"status": "string"},
            transitions=[
                TransitionDef(
                    src="q0", dst="q1", action="proceed",
                    args=[{"var": "status"}],
                    guard="status == 'active'",
                ),
            ],
        )
        tool = _make_tool("proceed", [("s", "string")])
        plan = compile_plan(plan_def, {"proceed": tool})

        guard = plan.transitions[0].guard
        self.assertIsInstance(guard, z3.BoolRef)
        status = z3.Const("status", z3.StringSort())
        result = z3.simplify(z3.substitute(
            guard, (status, z3.StringVal("active"))))
        self.assertTrue(z3.is_true(result))
        result_bad = z3.simplify(z3.substitute(
            guard, (status, z3.StringVal("inactive"))))
        self.assertTrue(z3.is_false(result_bad))


if __name__ == "__main__":
    unittest.main()
