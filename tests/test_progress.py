"""Tests for well-formedness verification (anchor.verify.progress)."""

import unittest

import z3

from anchor.plan import ActionContract, Plan, Transition, Var
from anchor.verify.progress import (
    guard_feasible,
    precondition_feasible,
    structurally_reach,
)


# ── Helpers ───────────────────────────────────────────────────────────────

def _trivial_contract(n_params=1, sort=None):
    """Contract with Pre=True, Post=True."""
    s = sort or z3.IntSort()
    params = tuple(z3.Const(f"p{i}", s) for i in range(n_params))
    r = z3.Const("r", s)
    return ActionContract(params=params, result=r,
                          pre=z3.BoolVal(True), post=z3.BoolVal(True))


# ── structurally_reach ────────────────────────────────────────────────────

class TestStructurallyReach(unittest.TestCase):

    def test_linear_plan_passes(self):
        """q0 → q1 → q2(accept) — all reachable states reach accepting."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}, "q2": {x: x_z3}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": _trivial_contract(), "b": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
                Transition(src="q1", dst="q2", action="b", args=(x,)),
            ],
            accepting={"q2"},
        )
        self.assertTrue(structurally_reach(plan))

    def test_dead_end_fails(self):
        """q0 → q1 (dead end, not accepting) and q0 → q2 (accepting).

        q1 is reachable but cannot reach any accepting state.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}, "q2": {x: x_z3}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": _trivial_contract(), "b": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
                Transition(src="q0", dst="q2", action="b", args=(x,)),
            ],
            accepting={"q2"},
        )
        self.assertFalse(structurally_reach(plan))

    def test_cycle_with_exit_passes(self):
        """q0 → q1 → q0 (cycle) with q1 → q2 (accepting exit).

        All reachable states {q0, q1, q2} can reach q2.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}, "q2": {x: x_z3}},
            initial_states={"q0"},
            actions={"a", "b", "c"},
            contracts={
                "a": _trivial_contract(), "b": _trivial_contract(),
                "c": _trivial_contract(),
            },
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
                Transition(src="q1", dst="q0", action="b", args=(x,)),
                Transition(src="q1", dst="q2", action="c", args=(x,)),
            ],
            accepting={"q2"},
        )
        self.assertTrue(structurally_reach(plan))

    def test_cycle_without_exit_fails(self):
        """q0 → q1 → q0 (cycle) with no exit to accepting state.

        q0 and q1 are reachable but cannot reach q2 (accepting).
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}, "q2": {x: x_z3}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": _trivial_contract(), "b": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
                Transition(src="q1", dst="q0", action="b", args=(x,)),
            ],
            accepting={"q2"},
        )
        self.assertFalse(structurally_reach(plan))

    def test_unreachable_dead_end_passes(self):
        """q0 → q1(accept). q3 is not reachable, so it doesn't matter
        that q3 can't reach an accepting state."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={
                "q0": {x: x_z3}, "q1": {x: x_z3}, "q3": {x: x_z3},
            },
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
        )
        self.assertTrue(structurally_reach(plan))

    def test_diamond_one_branch_dead(self):
        """Diamond: q0 → q1, q0 → q2, q1 → q3(accept), q2 is dead end.

        q2 is reachable but can't reach q3, so this fails.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={
                "q0": {x: x_z3}, "q1": {x: x_z3},
                "q2": {x: x_z3}, "q3": {x: x_z3},
            },
            initial_states={"q0"},
            actions={"a", "b", "c"},
            contracts={
                "a": _trivial_contract(), "b": _trivial_contract(),
                "c": _trivial_contract(),
            },
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
                Transition(src="q0", dst="q2", action="b", args=(x,)),
                Transition(src="q1", dst="q3", action="c", args=(x,)),
            ],
            accepting={"q3"},
        )
        self.assertFalse(structurally_reach(plan))

    def test_diamond_both_branches_merge(self):
        """Diamond: q0 → q1, q0 → q2, q1 → q3(accept), q2 → q3(accept).

        All states reach q3.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={
                "q0": {x: x_z3}, "q1": {x: x_z3},
                "q2": {x: x_z3}, "q3": {x: x_z3},
            },
            initial_states={"q0"},
            actions={"a", "b", "c", "d"},
            contracts={
                "a": _trivial_contract(), "b": _trivial_contract(),
                "c": _trivial_contract(), "d": _trivial_contract(),
            },
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
                Transition(src="q0", dst="q2", action="b", args=(x,)),
                Transition(src="q1", dst="q3", action="c", args=(x,)),
                Transition(src="q2", dst="q3", action="d", args=(x,)),
            ],
            accepting={"q3"},
        )
        self.assertTrue(structurally_reach(plan))


# ── guard_feasible ────────────────────────────────────────────────────────

class TestGuardFeasible(unittest.TestCase):

    def test_trivial_guards_pass(self):
        """All guards are True → trivially feasible."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
        )
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)

    def test_mutually_exclusive_guards_pass(self):
        """Two branches with mutually exclusive but covering guards.

        Guard1: x > 0, Guard2: x <= 0. Their disjunction is always True.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={
                "q0": {x: x_z3}, "q1": {x: x_z3}, "q2": {x: x_z3},
            },
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": _trivial_contract(), "b": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 > 0),
                Transition(src="q0", dst="q2", action="b", args=(x,),
                           guard=x_z3 <= 0),
            ],
            accepting={"q1", "q2"},
        )
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)

    def test_unsatisfiable_guard_fails(self):
        """Single outgoing transition with guard x > 0 ∧ x < 0 → infeasible."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=z3.And(x_z3 > 0, x_z3 < 0)),
            ],
            accepting={"q1"},
        )
        ok, msg = guard_feasible(plan)
        self.assertFalse(ok)
        self.assertIn("q0", msg)

    def test_guard_infeasible_under_input_constraint(self):
        """Input constrains x > 10, but the only guard requires x < 0.

        The guard is satisfiable in isolation but NOT under the state context.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 < 0),
            ],
            accepting={"q1"},
            input_constraints={x: x_z3 > 10},
        )
        ok, msg = guard_feasible(plan)
        self.assertFalse(ok)

    def test_no_outgoing_transitions_at_non_accepting(self):
        """Non-accepting state with no outgoing transitions → infeasible."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}, "q2": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q2"},
        )
        ok, msg = guard_feasible(plan)
        self.assertFalse(ok)
        self.assertIn("q1", msg)

    def test_accepting_state_no_outgoing_is_fine(self):
        """Accepting state with no outgoing transitions is fine."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
        )
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)

    def test_audit_example_guard_feasible(self):
        """The audit-compliance example from the formalization.

        Guards φ_normal and φ_urgent are mutually exclusive but covering.
        """
        r_var = Var("urgent_result")
        r_z3 = r_var.to_z3()
        x = Var("x")
        x_z3 = x.to_z3()

        fetchData = _trivial_contract()
        checkUrgent = ActionContract(
            params=(z3.Int("p0"),), result=z3.Int("r"),
            pre=z3.BoolVal(True), post=z3.BoolVal(True),
        )
        logAccess = _trivial_contract()
        sendEmail = _trivial_contract()

        plan = Plan(
            states={
                "l0": {x: x_z3},
                "l1": {x: x_z3, r_var: r_z3},
                "l2": {x: x_z3, r_var: r_z3},
                "l3": {x: x_z3, r_var: r_z3},
                "l4": {x: x_z3},
            },
            initial_states={"l0"},
            actions={"fetchData", "checkUrgent", "logAccess", "sendEmail"},
            contracts={
                "fetchData": fetchData, "checkUrgent": checkUrgent,
                "logAccess": logAccess, "sendEmail": sendEmail,
            },
            transitions=[
                Transition(src="l0", dst="l1", action="fetchData", args=(x,)),
                # Normal path: not urgent
                Transition(src="l1", dst="l2", action="checkUrgent",
                           args=(x,), guard=r_z3 == 0),
                # Urgent shortcut (bug: skips logAccess)
                Transition(src="l1", dst="l3", action="checkUrgent",
                           args=(x,), guard=r_z3 != 0),
                Transition(src="l2", dst="l3", action="logAccess", args=(x,)),
                Transition(src="l3", dst="l4", action="sendEmail", args=(x,)),
            ],
            accepting={"l4"},
        )
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)


# ── precondition_feasible ────────────────────────────────────────────────

class TestPreconditionFeasible(unittest.TestCase):

    def test_trivial_preconditions_pass(self):
        """Pre=True for all actions → trivially feasible."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_precondition_satisfied_by_guard(self):
        """Guard x > 0, Pre: p0 > 0. Since arg is x and guard ensures x > 0,
        the precondition is always satisfied when the guard holds."""
        x = Var("x")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 0,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 > 0),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_precondition_violated_by_guard(self):
        """Guard x < 0, Pre: p0 > 0. When guard holds, x < 0, so p0 = x < 0
        violates the precondition."""
        x = Var("x")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 0,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 < 0),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)

    def test_precondition_violated_under_input_constraint(self):
        """Input constrains x < 0, guard is True, Pre: p0 > 0.

        Under the input constraint, x is negative, so the precondition
        p0 > 0 (with p0 = x) is violated.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 0,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
            input_constraints={x: x_z3 < 0},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)

    def test_no_contract_skipped(self):
        """Transition with no contract in plan.contracts is skipped (passes)."""
        x = Var("x")
        x_z3 = x.to_z3()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={},  # no contracts at all
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_multi_param_precondition(self):
        """Action with two params: Pre: p0 > p1. Args: (x, y).
        Guard: x > y → satisfies Pre. Guard: x < y → violates Pre.
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0, p1 = z3.Int("p0"), z3.Int("p1")
        r = z3.Int("r")
        contract = ActionContract(
            params=(p0, p1), result=r,
            pre=p0 > p1,
            post=z3.BoolVal(True),
        )

        # Case 1: guard ensures x > y → passes
        plan_ok = Plan(
            states={"q0": {x: x_z3, y: y_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=(x, y), guard=x_z3 > y_z3),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan_ok)
        self.assertTrue(ok, msg)

        # Case 2: guard ensures x < y → fails (x < y but need p0 > p1)
        plan_bad = Plan(
            states={"q0": {x: x_z3, y: y_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=(x, y), guard=x_z3 < y_z3),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan_bad)
        self.assertFalse(ok)

    def test_underspecified_contract_detected(self):
        """Example from formalization: under-specified contract with
        a stronger Pre causes well-formedness check (3) to fail.

        Pre: p0 > 100 (too strong). Guard: True. No input constraint
        restricts x to > 100, so guard ∧ ¬Pre (i.e., x ≤ 100) is SAT.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 100,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)

    def test_input_constraint_rescues_strong_pre(self):
        """Same as above, but input constraint x > 100 makes Pre satisfiable."""
        x = Var("x")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")
        contract = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 100,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,)),
            ],
            accepting={"q1"},
            input_constraints={x: x_z3 > 100},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_postcondition_propagates_to_guard(self):
        """Chain q0 →(a)→ q1 →(b)→ q2.

        Action a: Post r > 0. The result is stored as variable y.
        Action b: Guard y > 0 at q1.
        Since the postcondition guarantees y > 0, the guard is feasible.
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > 0,  # guarantees result is positive
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={y: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(x,),
                           guard=y_z3 > 0),  # feasible thanks to post of a
            ],
            accepting={"q2"},
        )
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)

    def test_postcondition_makes_guard_infeasible(self):
        """Chain q0 →(a)→ q1 →(b)→ q2.

        Action a: Post r < 0. The result is stored as variable y.
        Action b: Guard y > 0 at q1.
        The postcondition forces y < 0, but the guard requires y > 0.
        Under value summaries, the guard is infeasible at q1.
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r < 0,  # guarantees result is negative
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={y: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(x,),
                           guard=y_z3 > 0),  # infeasible: post says y < 0
            ],
            accepting={"q2"},
        )
        ok, msg = guard_feasible(plan)
        self.assertFalse(ok)

    def test_postcondition_chain_pre_check(self):
        """Chain q0 →(a)→ q1 →(b)→ q2.

        Action a: Post r > 10. Result stored as y.
        Action b: Pre p0 > 5, arg is y.
        Since post of a ensures y > 10 > 5, the precondition of b is valid.
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > 10,
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 5,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={y: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(y,)),
            ],
            accepting={"q2"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_postcondition_chain_pre_violation(self):
        """Chain q0 →(a)→ q1 →(b)→ q2.

        Action a: Post r < 0. Result stored as y.
        Action b: Pre p0 > 5, arg is y.
        Post of a forces y < 0, which violates pre of b (p0 > 5).
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r < 0,
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 5,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={y: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(y,)),
            ],
            accepting={"q2"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)

    def test_three_step_chain_post_propagation(self):
        """Chain q0 →(a)→ q1 →(b)→ q2 →(c)→ q3.

        a: Post r > x (result bigger than input).
        b: Post r == p0 * 2 (doubles the input). Args: (y) where y = result of a.
        c: Pre p0 > 20. Args: (z) where z = result of b.
        Input constraint: x > 5.

        Then: y > 5 (from post of a, since x > 5).
              z == y * 2 > 10 (from post of b).
        But pre of c requires p0 > 20, z might be as low as 12 (y=6, z=12).
        So precondition of c can be violated → should fail.
        """
        x = Var("x")
        y = Var("y")
        z = Var("z")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        z_z3 = z.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > p0,  # result > input
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r == p0 * 2,  # doubles the input
        )
        contract_c = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 20,  # needs arg > 20
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}, "q3": {}},
            initial_states={"q0"},
            actions={"a", "b", "c"},
            contracts={"a": contract_a, "b": contract_b, "c": contract_c},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={y: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(y,),
                           update={z: contract_b.result}),
                Transition(src="q2", dst="q3", action="c", args=(z,)),
            ],
            accepting={"q3"},
            input_constraints={x: x_z3 > 5},
        )
        ok, msg = precondition_feasible(plan)
        # y > 5 (post a), z = 2*y so z > 10, but z might be 12 < 20
        self.assertFalse(ok)

    def test_three_step_chain_post_propagation_passes(self):
        """Same chain as above but input constraint x > 10.

        y > 10, z = 2*y > 20, so pre of c (p0 > 20) is satisfied.
        """
        x = Var("x")
        y = Var("y")
        z = Var("z")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        z_z3 = z.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > p0,
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r == p0 * 2,
        )
        contract_c = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 20,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}, "q3": {}},
            initial_states={"q0"},
            actions={"a", "b", "c"},
            contracts={"a": contract_a, "b": contract_b, "c": contract_c},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={y: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(y,),
                           update={z: contract_b.result}),
                Transition(src="q2", dst="q3", action="c", args=(z,)),
            ],
            accepting={"q3"},
            input_constraints={x: x_z3 > 10},
        )
        ok, msg = precondition_feasible(plan)
        # y > 10, z = 2*y > 20, so p0 = z > 20 ✓
        self.assertTrue(ok, msg)

    def test_branch_with_different_postconditions(self):
        """Diamond: q0 →(a, guard x>0)→ q1, q0 →(b, guard x≤0)→ q1.

        a: Post r > 100.  b: Post r < -100.
        Then at q1, y (the result) satisfies y > 100 ∨ y < -100.
        Transition from q1 →(c)→ q2 with Pre: |p0| > 50.
        Since y > 100 or y < -100, |y| > 50 always holds → passes.
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > 100,
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r < -100,
        )
        contract_c = ActionContract(
            params=(p0,), result=r,
            pre=z3.Or(p0 > 50, p0 < -50),  # |p0| > 50
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b", "c"},
            contracts={"a": contract_a, "b": contract_b, "c": contract_c},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 > 0, update={y: contract_a.result}),
                Transition(src="q0", dst="q1", action="b", args=(x,),
                           guard=x_z3 <= 0, update={y: contract_b.result}),
                Transition(src="q1", dst="q2", action="c", args=(y,)),
            ],
            accepting={"q2"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_branch_postcondition_too_weak_for_pre(self):
        """Same diamond, but pre of c requires p0 > 200.

        Branch a gives y > 100 which doesn't guarantee y > 200.
        So the precondition can be violated → fails.
        """
        x = Var("x")
        y = Var("y")
        x_z3 = x.to_z3()
        y_z3 = y.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > 100,  # only guarantees > 100, not > 200
        )
        contract_b = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=r > 300,  # this branch is fine
        )
        contract_c = ActionContract(
            params=(p0,), result=r,
            pre=p0 > 200,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b", "c"},
            contracts={"a": contract_a, "b": contract_b, "c": contract_c},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 > 0, update={y: contract_a.result}),
                Transition(src="q0", dst="q1", action="b", args=(x,),
                           guard=x_z3 <= 0, update={y: contract_b.result}),
                Transition(src="q1", dst="q2", action="c", args=(y,)),
            ],
            accepting={"q2"},
        )
        ok, msg = precondition_feasible(plan)
        # y could be 150 (from branch a: r > 100), which violates p0 > 200
        print(msg)
        self.assertFalse(ok)


# ── Integration: all three checks together ────────────────────────────────

class TestWellFormednessIntegration(unittest.TestCase):

    def test_audit_example_well_formed(self):
        """The audit notification plan from the formalization.

        Well-formedness should pass: structurally reachable, guards feasible,
        preconditions feasible. (The temporal bug before(logAccess, sendEmail)
        is a correctness issue, not a well-formedness issue.)
        """
        x = Var("x")
        x_z3 = x.to_z3()
        r_var = Var("urgent_result")
        r_z3 = r_var.to_z3()

        trivial = _trivial_contract()
        plan = Plan(
            states={
                "l0": {x: x_z3},
                "l1": {x: x_z3, r_var: r_z3},
                "l2": {x: x_z3, r_var: r_z3},
                "l3": {x: x_z3, r_var: r_z3},
                "l4": {x: x_z3},
            },
            initial_states={"l0"},
            actions={"fetchData", "checkUrgent", "logAccess", "sendEmail"},
            contracts={
                "fetchData": trivial, "checkUrgent": trivial,
                "logAccess": trivial, "sendEmail": trivial,
            },
            transitions=[
                Transition(src="l0", dst="l1", action="fetchData", args=(x,)),
                Transition(src="l1", dst="l2", action="checkUrgent",
                           args=(x,), guard=r_z3 == 0),
                Transition(src="l1", dst="l3", action="checkUrgent",
                           args=(x,), guard=r_z3 != 0),
                Transition(src="l2", dst="l3", action="logAccess", args=(x,)),
                Transition(src="l3", dst="l4", action="sendEmail", args=(x,)),
            ],
            accepting={"l4"},
        )
        self.assertTrue(structurally_reach(plan))
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_broken_plan_fails_all_three(self):
        """A plan where:
        - q0 → q1 (guard: x > 0, Pre: p0 < 0) — guard ∧ Pre contradictory
        - q2 is dead end (reachable but not connected to accepting)
        - q1 is non-accepting with no outgoing transitions

        This fails all three well-formedness checks.
        """
        x = Var("x")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r = z3.Int("r")
        bad_contract = ActionContract(
            params=(p0,), result=r,
            pre=p0 < 0,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={
                "q0": {x: x_z3}, "q1": {x: x_z3},
                "q2": {x: x_z3}, "q3": {x: x_z3},
            },
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": bad_contract, "b": _trivial_contract()},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           guard=x_z3 > 0),
                Transition(src="q0", dst="q2", action="b", args=(x,)),
            ],
            accepting={"q3"},
        )
        # (1) q1 and q2 are dead ends
        self.assertFalse(structurally_reach(plan))
        # (2) q1 is non-accepting with no outgoing transitions
        ok, _ = guard_feasible(plan)
        self.assertFalse(ok)
        # (3) guard x > 0 ∧ Pre p0 < 0 (p0=x) → x > 0 ∧ x < 0 → unsat
        ok, _ = precondition_feasible(plan)
        self.assertFalse(ok)


# ── Array / Dictionary verification ───────────────────────────────────────

class TestArrayDictVerification(unittest.TestCase):
    """Tests for well-formedness checks with array and dict sorts."""

    def test_guard_feasible_with_array_select(self):
        """Guard: Select(arr, 0) > 0. Post of prior action guarantees Select(r, 0) > 5.
        Since 5 > 0, the guard is feasible."""
        x = Var("x")
        arr = Var("arr")
        x_z3 = x.to_z3()
        arr_z3 = arr.to_z3_array()
        p0 = z3.Int("p0")
        r = z3.Array("r", z3.IntSort(), z3.IntSort())

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=z3.Select(r, 0) > 5,
        )
        trivial = _trivial_contract()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": trivial},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={arr: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(x,),
                           guard=z3.Select(arr_z3, 0) > 0),
            ],
            accepting={"q2"},
        )
        ok, msg = guard_feasible(plan)
        self.assertTrue(ok, msg)

    def test_guard_infeasible_with_array_select(self):
        """Guard: Select(arr, 0) > 100. Post only guarantees Select(r, 0) < 0.
        Guard is infeasible under the value summary."""
        x = Var("x")
        arr = Var("arr")
        x_z3 = x.to_z3()
        arr_z3 = arr.to_z3_array()
        p0 = z3.Int("p0")
        r = z3.Array("r", z3.IntSort(), z3.IntSort())

        contract_a = ActionContract(
            params=(p0,), result=r,
            pre=z3.BoolVal(True),
            post=z3.Select(r, 0) < 0,
        )
        trivial = _trivial_contract()
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": trivial},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={arr: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(x,),
                           guard=z3.Select(arr_z3, 0) > 100),
            ],
            accepting={"q2"},
        )
        ok, msg = guard_feasible(plan)
        self.assertFalse(ok)

    def test_precondition_with_dict_element(self):
        """Action b: Pre Select(dict_param, "key") > 0.
        Action a: Post Select(r, "key") > 10. Since 10 > 0, pre is valid."""
        x = Var("x")
        d = Var("d")
        x_z3 = x.to_z3()
        d_z3 = d.to_z3_dict()
        p0 = z3.Int("p0")
        r_dict = z3.Array("r", z3.StringSort(), z3.IntSort())
        p_dict = z3.Array("pd", z3.StringSort(), z3.IntSort())
        r_int = z3.Int("r2")

        contract_a = ActionContract(
            params=(p0,), result=r_dict,
            pre=z3.BoolVal(True),
            post=z3.Select(r_dict, z3.StringVal("key")) > 10,
        )
        contract_b = ActionContract(
            params=(p_dict,), result=r_int,
            pre=z3.Select(p_dict, z3.StringVal("key")) > 0,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={d: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(d,)),
            ],
            accepting={"q2"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_precondition_violation_with_dict_element(self):
        """Action a: Post Select(r, "key") < 0. Action b: Pre Select(pd, "key") > 0.
        Since post forces key < 0 but pre needs key > 0 → violation."""
        x = Var("x")
        d = Var("d")
        x_z3 = x.to_z3()
        d_z3 = d.to_z3_dict()
        p0 = z3.Int("p0")
        r_dict = z3.Array("r", z3.StringSort(), z3.IntSort())
        p_dict = z3.Array("pd", z3.StringSort(), z3.IntSort())
        r_int = z3.Int("r2")

        contract_a = ActionContract(
            params=(p0,), result=r_dict,
            pre=z3.BoolVal(True),
            post=z3.Select(r_dict, z3.StringVal("key")) < 0,
        )
        contract_b = ActionContract(
            params=(p_dict,), result=r_int,
            pre=z3.Select(p_dict, z3.StringVal("key")) > 0,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={d: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(d,)),
            ],
            accepting={"q2"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)

    def test_array_precondition_chain(self):
        """Action a: Post Select(r, 0) > p0. Input x > 5.
        Action b: Pre Select(arr_param, 0) > 3.
        Since x > 5 and Select(r, 0) > x > 5 > 3, pre is valid."""
        x = Var("x")
        arr = Var("arr")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r_arr = z3.Array("r", z3.IntSort(), z3.IntSort())
        p_arr = z3.Array("pa", z3.IntSort(), z3.IntSort())
        r_int = z3.Int("r2")

        contract_a = ActionContract(
            params=(p0,), result=r_arr,
            pre=z3.BoolVal(True),
            post=z3.Select(r_arr, 0) > p0,
        )
        contract_b = ActionContract(
            params=(p_arr,), result=r_int,
            pre=z3.Select(p_arr, 0) > 3,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={arr: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(arr,)),
            ],
            accepting={"q2"},
            input_constraints={x: x_z3 > 5},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_array_precondition_chain_fails(self):
        """Same as above but input x > 1 only.
        Select(r, 0) > x where x >= 2, so Select(r,0) >= 3.
        Pre of b: Select(pa, 0) > 3. Select(r,0) could be 3 which is not > 3."""
        x = Var("x")
        arr = Var("arr")
        x_z3 = x.to_z3()
        p0 = z3.Int("p0")
        r_arr = z3.Array("r", z3.IntSort(), z3.IntSort())
        p_arr = z3.Array("pa", z3.IntSort(), z3.IntSort())
        r_int = z3.Int("r2")

        contract_a = ActionContract(
            params=(p0,), result=r_arr,
            pre=z3.BoolVal(True),
            post=z3.Select(r_arr, 0) > p0,
        )
        contract_b = ActionContract(
            params=(p_arr,), result=r_int,
            pre=z3.Select(p_arr, 0) > 3,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}, "q2": {}},
            initial_states={"q0"},
            actions={"a", "b"},
            contracts={"a": contract_a, "b": contract_b},
            transitions=[
                Transition(src="q0", dst="q1", action="a", args=(x,),
                           update={arr: contract_a.result}),
                Transition(src="q1", dst="q2", action="b", args=(arr,)),
            ],
            accepting={"q2"},
            input_constraints={x: x_z3 > 1},
        )
        ok, msg = precondition_feasible(plan)
        # x > 1 → x >= 2, Select(r,0) > x → Select(r,0) >= 3
        # but pre needs Select(pa,0) > 3, and Select(r,0) could be 3
        self.assertFalse(ok)

    def test_literal_list_arg_precondition(self):
        """Action with literal list argument [5, 10, 15].
        Pre: Select(arr_param, 1) > 8. Since list[1] = 10 > 8 → passes."""
        x = Var("x")
        x_z3 = x.to_z3()
        p_arr = z3.Array("pa", z3.IntSort(), z3.IntSort())
        r = z3.Int("r")

        contract = ActionContract(
            params=(p_arr,), result=r,
            pre=z3.Select(p_arr, 1) > 8,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=([5, 10, 15],)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_literal_list_arg_precondition_fails(self):
        """Same but list is [5, 7, 15]. Pre: Select(pa, 1) > 8. 7 < 8 → fails."""
        x = Var("x")
        x_z3 = x.to_z3()
        p_arr = z3.Array("pa", z3.IntSort(), z3.IntSort())
        r = z3.Int("r")

        contract = ActionContract(
            params=(p_arr,), result=r,
            pre=z3.Select(p_arr, 1) > 8,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=([5, 7, 15],)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)

    def test_literal_dict_arg_precondition(self):
        """Action with literal dict arg {"status": 200}.
        Pre: Select(pd, "status") == 200 → passes."""
        x = Var("x")
        x_z3 = x.to_z3()
        p_dict = z3.Array("pd", z3.StringSort(), z3.IntSort())
        r = z3.Int("r")

        contract = ActionContract(
            params=(p_dict,), result=r,
            pre=z3.Select(p_dict, z3.StringVal("status")) == 200,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=({"status": 200},)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertTrue(ok, msg)

    def test_literal_dict_arg_precondition_fails(self):
        """Dict arg {"status": 404}. Pre: Select(pd, "status") == 200. 404 ≠ 200 → fails."""
        x = Var("x")
        x_z3 = x.to_z3()
        p_dict = z3.Array("pd", z3.StringSort(), z3.IntSort())
        r = z3.Int("r")

        contract = ActionContract(
            params=(p_dict,), result=r,
            pre=z3.Select(p_dict, z3.StringVal("status")) == 200,
            post=z3.BoolVal(True),
        )
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {}},
            initial_states={"q0"},
            actions={"a"},
            contracts={"a": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="a",
                           args=({"status": 404},)),
            ],
            accepting={"q1"},
        )
        ok, msg = precondition_feasible(plan)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
