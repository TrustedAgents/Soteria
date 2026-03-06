"""Unit tests for the Plan representation."""

import unittest

import z3

from anchor.plan import (
    ActionContract,
    Plan,
    State,
    Transition,
    Var,
)


class TestVar(unittest.TestCase):
    def test_to_z3_default_sort(self):
        v = Var("x")
        c = v.to_z3()
        self.assertEqual(c.sort(), z3.IntSort())
        self.assertEqual(str(c), "x")

    def test_to_z3_custom_sort(self):
        v = Var("y")
        c = v.to_z3(z3.StringSort())
        self.assertEqual(c.sort(), z3.StringSort())

    def test_hashable_and_eq(self):
        self.assertEqual(Var("x"), Var("x"))
        self.assertNotEqual(Var("x"), Var("y"))
        self.assertEqual(hash(Var("x")), hash(Var("x")))
        # Can be used as dict key
        d = {Var("a"): 1, Var("b"): 2}
        self.assertEqual(d[Var("a")], 1)

    def test_not_confused_with_string(self):
        self.assertNotEqual(Var("x"), "x")


class TestActionContract(unittest.TestCase):
    def test_construction(self):
        p = z3.Int("p")
        r = z3.Int("r")
        c = ActionContract(
            params=(p,),
            result=r,
            pre=p > 0,
            post=r >= p,
        )
        self.assertEqual(len(c.params), 1)
        self.assertIs(c.result, r)

    def test_frozen(self):
        p = z3.Int("p")
        r = z3.Int("r")
        c = ActionContract(params=(p,), result=r, pre=z3.BoolVal(True), post=z3.BoolVal(True))
        with self.assertRaises(AttributeError):
            c.pre = z3.BoolVal(False)


class TestTransition(unittest.TestCase):
    def test_default_guard_and_update(self):
        t = Transition(src="q0", dst="q1", action="f", args=(Var("x"),))
        self.assertTrue(z3.is_true(t.guard))
        self.assertEqual(t.update, {})

    def test_z3_guard(self):
        x = z3.Int("x")
        t = Transition(
            src="q0", dst="q1", action="f",
            args=(Var("x"),),
            guard=x > 0,
        )
        simplified = z3.simplify(z3.substitute(t.guard, (x, z3.IntVal(5))))
        self.assertTrue(z3.is_true(simplified))

    def test_symbolic_update(self):
        r = z3.Int("r")
        y = Var("y")
        t = Transition(
            src="q0", dst="q1", action="f",
            args=(),
            update={y: r},
        )
        self.assertIn(y, t.update)
        self.assertIs(t.update[y], r)


class TestPlan(unittest.TestCase):
    def _make_plan(self) -> Plan:
        """Build a small two-state plan for testing."""
        ValSort = z3.DeclareSort("Val")
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3(ValSort)
        y_z3 = y.to_z3(ValSort)
        r = z3.Const("r", ValSort)

        q0: State = {x: x_z3, y: y_z3}
        q1: State = {x: x_z3, y: y_z3}

        contract = ActionContract(
            params=(z3.Const("p", ValSort),),
            result=r,
            pre=z3.BoolVal(True),
            post=z3.BoolVal(True),
        )

        t = Transition(
            src="q0", dst="q1", action="fetch",
            args=(x,),
            guard=z3.BoolVal(True),
            update={y: r},
        )

        return Plan(
            states={"q0": q0, "q1": q1},
            initial_states={"q0"},
            actions={"fetch"},
            contracts={"fetch": contract},
            transitions=[t],
            accepting={"q1"},
        )

    def test_initial_label(self):
        plan = self._make_plan()
        self.assertEqual(plan.initial_label, "q0")

    def test_initial_label_multiple_raises(self):
        plan = self._make_plan()
        plan.initial_states = {"q0", "q1"}
        with self.assertRaises(ValueError):
            _ = plan.initial_label

    def test_initial_context(self):
        plan = self._make_plan()
        ctx = plan.initial_context
        self.assertIn("x", ctx)
        self.assertIn("y", ctx)

    def test_transitions_from(self):
        plan = self._make_plan()
        self.assertEqual(len(plan.transitions_from("q0")), 1)
        self.assertEqual(len(plan.transitions_from("q1")), 0)
        self.assertEqual(len(plan.transitions_from("nonexistent")), 0)

    def test_state_vars(self):
        plan = self._make_plan()
        self.assertEqual(plan.state_vars("q0"), {Var("x"), Var("y")})
        self.assertEqual(plan.state_vars("nonexistent"), set())

    def test_accepting(self):
        plan = self._make_plan()
        self.assertIn("q1", plan.accepting)
        self.assertNotIn("q0", plan.accepting)

    def test_actions(self):
        plan = self._make_plan()
        self.assertIn("fetch", plan.actions)


class TestPopulateValueSummaries(unittest.TestCase):
    """Tests for Plan.populate_value_summaries."""

    def test_single_transition_postcondition(self):
        """Updated variable gets the postcondition of the action."""
        x = Var("x")
        result = Var("result")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > p0,  # postcondition: result > param
        )
        plan = Plan(
            states={
                "q0": {x: x_z3},
                "q1": {},  # to be populated
            },
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(
                    src="q0", dst="q1", action="do",
                    args=(x,),
                    update={result: contract.result},
                ),
            ],
            accepting={"q1"},
        )
        plan.populate_value_summaries()

        q1 = plan.states["q1"]
        self.assertIn(result, q1)
        # The postcondition r > p0 with p0 → x and r → result gives:
        # result > x
        result_z3 = result.to_z3()
        expected = result_z3 > x_z3
        solver = z3.Solver()
        solver.add(q1[result] != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_carried_forward_variable(self):
        """Variables not in δ retain the source state summary."""
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        r = z3.Int("r")

        contract = ActionContract(
            params=(z3.Int("p0"),), result=r,
            pre=z3.BoolVal(True), post=z3.BoolVal(True),
        )
        plan = Plan(
            states={
                "q0": {x: x_z3, y: y_z3},
                "q1": {},
            },
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(
                    src="q0", dst="q1", action="do",
                    args=(x,),
                    update={Var("result"): r},
                ),
            ],
            accepting={"q1"},
        )
        plan.populate_value_summaries()

        q1 = plan.states["q1"]
        # x and y should be carried forward from q0
        self.assertIn(x, q1)
        self.assertIn(y, q1)
        # Their summaries should be the equality predicates from q0
        self.assertTrue(q1[x].eq(x_z3 == x_z3))
        self.assertTrue(q1[y].eq(y_z3 == y_z3))

    def test_multiple_incoming_transitions_disjunction(self):
        """Multiple transitions updating the same variable → disjunction."""
        x = Var("x")
        result = Var("result")
        x_z3 = x.to_z3()

        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True), post=r > 0,
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True), post=r < 0,
        )
        plan = Plan(
            states={
                "q0": {x: x_z3},
                "q1": {x: x_z3},
                "q2": {},
            },
            initial_states={"q0", "q1"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(
                    src="q0", dst="q2", action="a",
                    args=(x,), update={result: r},
                ),
                Transition(
                    src="q1", dst="q2", action="b",
                    args=(x,), update={result: r},
                ),
            ],
            accepting={"q2"},
        )
        plan.populate_value_summaries()

        q2 = plan.states["q2"]
        self.assertIn(result, q2)
        # Should be Or(result > 0, result < 0) after r → result substitution
        result_z3 = result.to_z3()
        summary = q2[result]
        # Verify it's a disjunction: result=5 satisfies it, result=-3 satisfies it
        solver = z3.Solver()
        solver.push()
        solver.add(z3.Not(z3.substitute(summary, (result_z3, z3.IntVal(5)))))
        self.assertEqual(solver.check(), z3.unsat)  # 5 > 0, so Or holds
        solver.pop()

        solver.push()
        solver.add(z3.Not(z3.substitute(summary, (result_z3, z3.IntVal(-3)))))
        self.assertEqual(solver.check(), z3.unsat)  # -3 < 0, so Or holds
        solver.pop()

    def test_chain_of_transitions(self):
        """Value summaries propagate through a chain q0 → q1 → q2."""
        x = Var("x")
        y = Var("y")
        res = Var("res")
        x_z3 = x.to_z3()

        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract_f = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True), post=r > p0,
        )
        contract_g = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True), post=r == p0 + 1,
        )
        plan = Plan(
            states={
                "q0": {x: x_z3},
                "q1": {},
                "q2": {},
            },
            initial_states={"q0"},
            actions={"f", "g"},
            contracts={"f": contract_f, "g": contract_g},
            transitions=[
                Transition(
                    src="q0", dst="q1", action="f",
                    args=(x,), update={y: r},
                ),
                Transition(
                    src="q1", dst="q2", action="g",
                    args=(x,), update={res: r},
                ),
            ],
            accepting={"q2"},
        )
        plan.populate_value_summaries()

        # q1: x carried forward, y gets post of f (r > x)
        q1 = plan.states["q1"]
        self.assertIn(x, q1)
        self.assertIn(y, q1)

        # q2: x carried forward from q1, y carried forward from q1,
        #     res gets post of g (r == p0 + 1) with p0 → x_z3
        q2 = plan.states["q2"]
        self.assertIn(x, q2)
        self.assertIn(y, q2)
        self.assertIn(res, q2)

    def test_initial_state_becomes_equality_predicate(self):
        """Initial states are converted to equality predicates (v == expr)."""
        x = Var("x")
        x_z3 = x.to_z3()
        r = z3.Int("r")

        plan = Plan(
            states={
                "q0": {x: x_z3},
                "q1": {},
            },
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": ActionContract(
                params=(z3.Int("p0"),), result=r,
                pre=z3.BoolVal(True), post=z3.BoolVal(True),
            )},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={Var("res"): r}),
            ],
            accepting={"q1"},
        )
        plan.populate_value_summaries()

        q0 = plan.states["q0"]
        self.assertIn(x, q0)
        # Summary should be the equality predicate x == x_z3
        self.assertTrue(q0[x].eq(x_z3 == x_z3))

    def test_no_contract_defaults_to_true(self):
        """Variable updated by action with no contract gets BoolVal(True)."""
        x = Var("x")
        res = Var("res")
        x_z3 = x.to_z3()

        plan = Plan(
            states={
                "q0": {x: x_z3},
                "q1": {},
            },
            initial_states={"q0"},
            actions={"do"},
            contracts={},  # no contracts
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={res: z3.Int("r")}),
            ],
            accepting={"q1"},
        )
        plan.populate_value_summaries()

        q1 = plan.states["q1"]
        self.assertIn(res, q1)
        self.assertTrue(z3.is_true(q1[res]))


    def test_cycle_reaches_fixpoint(self):
        """A plan with a back-edge (cycle) should reach a fixpoint.

        Models the trip-booking budget-retry pattern:
        q0 → q1 (searchFlight) → q2 (checkBudget, pass) → q3
                                   ↘ (checkBudget, fail) → q1 (back-edge)
        """
        x = Var("x")
        fl = Var("fl")
        fp = Var("fp")
        x_z3 = x.to_z3()

        p0, p1 = z3.Int("p0"), z3.Int("p1")
        r = z3.Int("r")

        search_contract = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True), post=r > 0,  # result is positive
        )
        check_contract = ActionContract(
            params=(p0, p1), result=r,
            pre=z3.BoolVal(True), post=z3.BoolVal(True),
        )

        plan = Plan(
            states={
                "q0": {x: x_z3},
                "q1": {},
                "q2": {},
                "q3": {},
            },
            initial_states={"q0"},
            actions={"search", "check"},
            contracts={"search": search_contract, "check": check_contract},
            transitions=[
                Transition(
                    src="q0", dst="q1", action="search",
                    args=(x,), update={fl: r, fp: r},
                ),
                # Pass: q1 → q2
                Transition(
                    src="q1", dst="q2", action="check",
                    args=(fp, x),
                ),
                # Fail: q1 → q0 (back-edge / retry)
                Transition(
                    src="q1", dst="q0", action="check",
                    args=(fp, x),
                ),
            ],
            accepting={"q2"},
        )
        plan.populate_value_summaries()

        # q1 should have fl and fp (from search postcondition)
        q1 = plan.states["q1"]
        self.assertIn(fl, q1)
        self.assertIn(fp, q1)

        # q0 should still have x (carried back from q1 via the back-edge,
        # plus original), and the fixpoint should converge
        q0 = plan.states["q0"]
        self.assertIn(x, q0)


    def test_idempotent(self):
        """Calling populate_value_summaries twice gives the same result."""
        x = Var("x")
        result = Var("result")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True), post=r > p0,
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={result: r}),
            ],
            accepting={"q1"},
        )

        plan.populate_value_summaries()
        states_after_first = {
            label: {v: e.sexpr() for v, e in s.items()}
            for label, s in plan.states.items()
        }

        plan.populate_value_summaries()
        states_after_second = {
            label: {v: e.sexpr() for v, e in s.items()}
            for label, s in plan.states.items()
        }

        self.assertEqual(states_after_first, states_after_second)


    def test_input_constraint_overrides_equality(self):
        """User-provided input_constraints replace the default v == expr."""
        x = Var("x")
        x_z3 = x.to_z3()
        r = z3.Int("r")
        p0 = z3.Int("p0")

        constraint = x_z3 > 0  # user says x is positive

        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": ActionContract(
                params=(p0,), result=r,
                pre=z3.BoolVal(True), post=r > p0,
            )},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={Var("res"): r}),
            ],
            accepting={"q1"},
            input_constraints={x: constraint},
        )
        plan.populate_value_summaries()

        # q0 should use the user constraint, not x == x
        q0 = plan.states["q0"]
        self.assertTrue(q0[x].eq(constraint))

        # q1 should carry forward the constraint
        q1 = plan.states["q1"]
        self.assertIn(x, q1)
        self.assertTrue(q1[x].eq(constraint))

    def test_input_constraint_partial(self):
        """Constraints on some variables; others get default equality."""
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        r = z3.Int("r")

        plan = Plan(
            states={"q0": {x: x_z3, y: y_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": ActionContract(
                params=(z3.Int("p0"),), result=r,
                pre=z3.BoolVal(True), post=z3.BoolVal(True),
            )},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={Var("res"): r}),
            ],
            accepting={"q1"},
            input_constraints={x: x_z3 > 0},  # only x constrained
        )
        plan.populate_value_summaries()

        q0 = plan.states["q0"]
        # x uses the user constraint
        self.assertTrue(q0[x].eq(x_z3 > 0))
        # y gets the default equality predicate
        self.assertTrue(q0[y].eq(y_z3 == y_z3))


# ── Array / Dictionary value summaries ─────────────────────────────────────

class TestArrayDictValueSummaries(unittest.TestCase):
    """Tests for populate_value_summaries with array and dict sorts."""

    def test_array_postcondition_propagates(self):
        """Action returns array with Select(r, 0) > 0. Summary propagates."""
        x = Var("x")
        arr_result = Var("arr_result")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Array("r", z3.IntSort(), z3.IntSort())

        contract = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=z3.Select(r, 0) > 0,
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={arr_result: contract.result}),
            ],
            accepting={"q1"},
        )
        plan.populate_value_summaries()

        q1 = plan.states["q1"]
        self.assertIn(arr_result, q1)
        # The summary should be Select(arr_result, 0) > 0
        arr_z3 = arr_result.to_z3_array()
        expected = z3.Select(arr_z3, 0) > 0
        solver = z3.Solver()
        solver.add(q1[arr_result] != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_dict_postcondition_propagates(self):
        """Action returns dict with Select(r, "status") == 1."""
        x = Var("x")
        result_var = Var("result")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Array("r", z3.StringSort(), z3.IntSort())

        contract = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=z3.Select(r, z3.StringVal("status")) == 1,
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={result_var: contract.result}),
            ],
            accepting={"q1"},
        )
        plan.populate_value_summaries()

        q1 = plan.states["q1"]
        self.assertIn(result_var, q1)
        # Summary: Select(result, "status") == 1
        d_z3 = result_var.to_z3_dict()
        expected = z3.Select(d_z3, z3.StringVal("status")) == 1
        solver = z3.Solver()
        solver.add(q1[result_var] != expected)
        self.assertEqual(solver.check(), z3.unsat)

    def test_array_chain_propagation(self):
        """q0 →(a)→ q1 →(b)→ q2. a returns array, b takes array element as arg."""
        x = Var("x")
        arr_var = Var("arr")
        res = Var("res")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r_arr = z3.Array("r", z3.IntSort(), z3.IntSort())
        r_int = z3.Int("r2")

        contract_a = ActionContract(
            params=(p0,), result=r_arr,
            pre=z3.BoolVal(True),
            post=z3.Select(r_arr, 0) > 10,
        )
        contract_b = ActionContract(
            params=(p0,), result=r_int,
            pre=z3.BoolVal(True),
            post=r_int == p0 + 1,
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=(x,), update={arr_var: contract_a.result}),
                Transition(src="q1", dst="q2", action="b",
                           args=(x,), update={res: contract_b.result}),
            ],
            accepting={"q2"},
        )
        plan.populate_value_summaries()

        # q1 should have arr_var with Select(arr, 0) > 10
        q1 = plan.states["q1"]
        self.assertIn(arr_var, q1)
        # q2 should have res, arr_var (carried forward), and x (carried forward)
        q2 = plan.states["q2"]
        self.assertIn(res, q2)
        self.assertIn(arr_var, q2)


if __name__ == "__main__":
    unittest.main()
