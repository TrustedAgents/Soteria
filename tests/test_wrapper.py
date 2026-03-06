"""
Tests for anchor.api.wrapper.PGASWrapper.

Each test builds a minimal Plan inline (without the MCP JSON path) so tests
are fast and self-contained.
"""

from __future__ import annotations

import unittest
from typing import Any

import z3

from anchor.api.wrapper import (
    BaseAgent,
    GuardrailViolation,
    PGASResult,
    PGASWrapper,
    PostconditionViolation,
    Tool,
)
from anchor.plan.plan import Plan
from anchor.plan.transition import ActionContract, Transition, Var
from anchor.system import Rule


# ---------------------------------------------------------------------------
# Plan-building helpers
# ---------------------------------------------------------------------------

def _int_const(name: str) -> z3.ExprRef:
    return z3.Const(name, z3.IntSort())


def _make_contract(
    param_name: str = "x",
    result_name: str = "$result",
    pre: z3.BoolRef | None = None,
    post: z3.BoolRef | None = None,
) -> ActionContract:
    x = _int_const(param_name)
    r = _int_const(result_name)
    return ActionContract(
        params=(x,),
        result=r,
        pre=pre if pre is not None else z3.BoolVal(True),
        post=post if post is not None else z3.BoolVal(True),
    )


def _simple_plan(
    action: str = "inc",
    contract: ActionContract | None = None,
    guard: z3.BoolRef | None = None,
    update: dict | None = None,
) -> Plan:
    """
    Two-state plan: s0 --action--> s1 (accepting).
    Variable: n : int, initialised to z3.Const("n", IntSort()).
    """
    n_var = Var("n")
    n_z3  = _int_const("n")

    transition = Transition(
        src="s0",
        dst="s1",
        action=action,
        args=(Var("n"),),          # one Var arg (arity = 1)
        guard=guard if guard is not None else z3.BoolVal(True),
        update=update or {},
    )
    return Plan(
        states={
            "s0": {n_var: n_z3},
            "s1": {},
        },
        initial_states={"s0"},
        actions={action},
        contracts={action: contract} if contract else {},
        transitions=[transition],
        accepting={"s1"},
    )


# ---------------------------------------------------------------------------
# Minimal agent implementations for testing
# ---------------------------------------------------------------------------

class _CallOnceAgent(BaseAgent):
    """Calls the first tool with fixed args and returns the result."""

    def __init__(self, tool_name: str, *args: Any) -> None:
        self._name = tool_name
        self._args = args

    def __call__(self, prompt: str, tools: list[Tool]) -> Any:
        tool = next(t for t in tools if t.name == self._name)
        return tool(*self._args)


class _CallSequenceAgent(BaseAgent):
    """Calls tools in a given sequence: [(name, *args), ...]."""

    def __init__(self, calls: list[tuple]) -> None:
        self._calls = calls

    def __call__(self, prompt: str, tools: list[Tool]) -> Any:
        tool_map = {t.name: t for t in tools}
        results = []
        for name, *args in self._calls:
            results.append(tool_map[name](*args))
        return results[-1] if results else None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPGASWrapperBasic(unittest.TestCase):

    def test_successful_run_reaches_accepting(self):
        """Simple plan with no contract: action fires, reaches accepting state."""
        plan = _simple_plan()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("inc", 5),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
        )
        res = wrapper.run("go", context={"n": 5})
        self.assertTrue(res.accepted)
        self.assertEqual(res.final_state, "s1")
        self.assertFalse(res.halted)
        self.assertEqual(res.violations, [])
        self.assertEqual(res.output, 6)

    def test_trace_contains_invoke_and_call(self):
        plan = _simple_plan()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("inc", 10),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
        )
        res = wrapper.run("go", context={"n": 10})
        rules = [e.rule for e in res.trace]
        self.assertIn(Rule.INVOKE, rules)
        self.assertIn(Rule.CALL,   rules)

    def test_initial_state_not_accepting_before_action(self):
        plan = _simple_plan()
        # Agent that does nothing
        wrapper = PGASWrapper(
            agent=lambda prompt, tools: "done",
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
        )
        res = wrapper.run("go", context={"n": 0})
        self.assertFalse(res.accepted)
        self.assertEqual(res.final_state, "s0")


class TestPGASWrapperGuard(unittest.TestCase):

    def _plan_with_positive_guard(self) -> Plan:
        n_var = Var("n")
        n_z3  = _int_const("n")
        guard = n_z3 > z3.IntVal(0)   # only fire if n > 0
        transition = Transition(
            src="s0", dst="s1", action="act",
            args=(Var("n"),),
            guard=guard, update={},
        )
        return Plan(
            states={"s0": {n_var: n_z3}, "s1": {}},
            initial_states={"s0"},
            actions={"act"},
            contracts={},
            transitions=[transition],
            accepting={"s1"},
        )

    def test_guard_satisfied_succeeds(self):
        plan = self._plan_with_positive_guard()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", 5),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x)],
        )
        res = wrapper.run("go", context={"n": 5})
        self.assertTrue(res.accepted)
        self.assertEqual(res.violations, [])

    def test_guard_not_satisfied_logs_violation(self):
        plan = self._plan_with_positive_guard()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", -1),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x)],
            on_guardrail="log",
        )
        res = wrapper.run("go", context={"n": -1})
        self.assertFalse(res.accepted)
        self.assertEqual(len(res.violations), 1)
        self.assertIn("GUARDRAIL", res.violations[0])

    def test_guard_not_satisfied_raises(self):
        plan = self._plan_with_positive_guard()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", -1),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x)],
            on_guardrail="error",
        )
        with self.assertRaises(GuardrailViolation) as cm:
            wrapper.run("go", context={"n": -1})
        self.assertEqual(cm.exception.action, "act")


class TestPGASWrapperPrecondition(unittest.TestCase):

    def _plan_with_precond(self) -> Plan:
        """Contract: pre = x > 0, post = true."""
        x = _int_const("x")
        contract = ActionContract(
            params=(x,),
            result=_int_const("$result"),
            pre=x > z3.IntVal(0),
            post=z3.BoolVal(True),
        )
        return _simple_plan(action="act", contract=contract)

    def test_precondition_satisfied(self):
        plan = self._plan_with_precond()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", 3),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x * 2)],
        )
        res = wrapper.run("go", context={"n": 3})
        self.assertTrue(res.accepted)

    def test_precondition_not_satisfied_logs(self):
        plan = self._plan_with_precond()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", -5),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x * 2)],
            on_guardrail="log",
        )
        res = wrapper.run("go", context={"n": -5})
        self.assertFalse(res.accepted)
        self.assertEqual(len(res.violations), 1)
        self.assertIn("GUARDRAIL", res.violations[0])

    def test_precondition_not_satisfied_raises(self):
        plan = self._plan_with_precond()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", -5),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x * 2)],
            on_guardrail="error",
        )
        with self.assertRaises(GuardrailViolation):
            wrapper.run("go", context={"n": -5})


class TestPGASWrapperPostcondition(unittest.TestCase):

    def _plan_with_postcond(self) -> Plan:
        """Contract: pre = true, post = $result > 0."""
        x = _int_const("x")
        r = _int_const("$result")
        contract = ActionContract(
            params=(x,),
            result=r,
            pre=z3.BoolVal(True),
            post=r > z3.IntVal(0),
        )
        return _simple_plan(action="act", contract=contract)

    def test_postcondition_satisfied(self):
        plan = self._plan_with_postcond()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", 1),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x + 1)],  # 1+1=2 > 0 ✓
        )
        res = wrapper.run("go", context={"n": 1})
        self.assertTrue(res.accepted)
        self.assertFalse(res.halted)

    def test_postcondition_violated_halts(self):
        plan = self._plan_with_postcond()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", 0),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: -1)],  # -1 > 0 ✗
            on_postcond_fail="halt",
        )
        res = wrapper.run("go", context={"n": 0})
        self.assertTrue(res.halted)
        self.assertFalse(res.accepted)
        rules = [e.rule for e in res.trace]
        self.assertIn(Rule.POST_FAIL, rules)

    def test_postcondition_violated_logged(self):
        plan = self._plan_with_postcond()
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("act", 0),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: -1)],
            on_postcond_fail="log",
        )
        res = wrapper.run("go", context={"n": 0})
        self.assertFalse(res.halted)
        self.assertEqual(len(res.violations), 1)
        self.assertIn("POSTCOND_FAIL", res.violations[0])


class TestPGASWrapperIntervention(unittest.TestCase):

    def test_custom_policy_rejected(self):
        """A Custom oracle that always rejects blocks the call and logs a violation."""
        from anchor.plan.annotation import Custom, Rejected as Rej

        plan = _simple_plan()

        def rejecting_policy(label, action, args):
            return Custom(oracle=lambda a, v: Rej("not allowed in test"))

        wrapper = PGASWrapper(
            agent=_CallOnceAgent("inc", 1),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
            policy=rejecting_policy,
            on_guardrail="log",
        )
        res = wrapper.run("go", context={"n": 1})
        self.assertFalse(res.accepted)
        self.assertEqual(len(res.violations), 1)
        self.assertIn("REJECTED", res.violations[0])
        rules = [e.rule for e in res.trace]
        self.assertIn(Rule.CALL_REJECTED, rules)


class TestPGASWrapperNonPlanTools(unittest.TestCase):

    def test_non_plan_tool_passes_through(self):
        """A tool not in the plan is forwarded to the agent without guardrails."""
        plan = _simple_plan()
        called = []
        extra = Tool("log_event", "Log", lambda msg: called.append(msg) or "ok")

        class _Agent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                tm = {t.name: t for t in tools}
                tm["log_event"]("hello")   # non-plan tool — no guardrails
                return tm["inc"](5)        # plan tool — guarded

        wrapper = PGASWrapper(
            agent=_Agent(),
            plan=plan,
            tools=[
                Tool("inc", "Increment", lambda x: x + 1),
                extra,
            ],
        )
        res = wrapper.run("go", context={"n": 5})
        self.assertTrue(res.accepted)
        self.assertEqual(called, ["hello"])

    def test_extra_tools_forwarded(self):
        """Tools passed via extra_tools in run() also pass through."""
        plan = _simple_plan()
        side_effect = []

        class _Agent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                tm = {t.name: t for t in tools}
                tm["debug"]("x")
                return tm["inc"](3)

        wrapper = PGASWrapper(
            agent=_Agent(),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
        )
        res = wrapper.run(
            "go",
            context={"n": 3},
            extra_tools=[Tool("debug", "Debug", lambda m: side_effect.append(m))],
        )
        self.assertTrue(res.accepted)
        self.assertEqual(side_effect, ["x"])


class TestPGASWrapperStateUpdate(unittest.TestCase):

    def test_update_reflected_in_context(self):
        """After a successful call, the plan context should be updated."""
        n_var = Var("n")
        n_z3  = _int_const("n")
        r     = _int_const("$result")
        x     = _int_const("x")
        contract = ActionContract(
            params=(x,), result=r,
            pre=z3.BoolVal(True), post=z3.BoolVal(True),
        )
        transition = Transition(
            src="s0", dst="s1", action="double",
            args=(Var("n"),),
            guard=z3.BoolVal(True),
            update={n_var: r},          # n ← $result
        )
        plan = Plan(
            states={"s0": {n_var: n_z3}, "s1": {}},
            initial_states={"s0"},
            actions={"double"},
            contracts={"double": contract},
            transitions=[transition],
            accepting={"s1"},
        )
        wrapper = PGASWrapper(
            agent=_CallOnceAgent("double", 7),
            plan=plan,
            tools=[Tool("double", "Double", lambda x: x * 2)],
        )
        res = wrapper.run("go", context={"n": 7})
        self.assertTrue(res.accepted)
        self.assertEqual(res.final_context.get("n"), 14)


class TestPGASWrapperDrop(unittest.TestCase):

    def test_tool_call_at_accepting_state_is_dropped(self):
        """Rule 4: tool calls at an accepting state should be silently dropped."""
        # One-state plan where s0 is both initial and accepting
        n_var = Var("n")
        n_z3  = _int_const("n")
        plan = Plan(
            states={"s0": {n_var: n_z3}},
            initial_states={"s0"},
            actions={"act"},
            contracts={},
            transitions=[],
            accepting={"s0"},
        )

        class _Agent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                result = tools[0](1)
                return result

        wrapper = PGASWrapper(
            agent=_Agent(),
            plan=plan,
            tools=[Tool("act", "Act", lambda x: x)],
        )
        res = wrapper.run("go", context={"n": 0})
        self.assertTrue(res.accepted)
        rules = [e.rule for e in res.trace]
        self.assertIn(Rule.DROP, rules)


class TestPGASWrapperEvalAction(unittest.TestCase):

    def test_eval_action_parameter(self):
        """PGASWrapper can be constructed with an eval_action function directly."""
        plan = _simple_plan()

        def my_eval(action, args):
            if action == "inc":
                return args[0] + 1, None
            return None, "unknown"

        wrapper = PGASWrapper(
            agent=_CallOnceAgent("inc", 3),
            plan=plan,
            eval_action=my_eval,
        )
        res = wrapper.run("go", context={"n": 3})
        self.assertTrue(res.accepted)
        self.assertEqual(res.output, 4)

    def test_missing_tools_and_eval_action_raises(self):
        plan = _simple_plan()
        with self.assertRaises(ValueError):
            PGASWrapper(agent=lambda p, t: None, plan=plan)


class TestPGASWrapperForceVarArgs(unittest.TestCase):

    def test_var_name_resolved_and_accepted(self):
        """force_var_args=True: passing a variable name resolves it and succeeds."""
        plan = _simple_plan()

        class _VarAgent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                tm = {t.name: t for t in tools}
                return tm["inc"]("$n")   # $-prefixed variable reference

        wrapper = PGASWrapper(
            agent=_VarAgent(),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
            force_var_args=True,
        )
        res = wrapper.run("go", context={"n": 4})
        self.assertTrue(res.accepted)
        self.assertEqual(res.output, 5)

    def test_literal_arg_passes_through(self):
        """force_var_args=True: a non-string arg (literal int) is not converted and
        matches a transition whose declared arg is the same literal value."""
        n_var = Var("n")
        n_z3 = _int_const("n")
        # Transition arg is the literal 1, not a Var
        transition = Transition(
            src="s0", dst="s1", action="inc",
            args=(1,),          # literal, not Var
            guard=z3.BoolVal(True),
            update={},
        )
        plan = Plan(
            states={"s0": {n_var: n_z3}, "s1": {}},
            initial_states={"s0"},
            actions={"inc"},
            contracts={},
            transitions=[transition],
            accepting={"s1"},
        )

        class _LiteralAgent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                tm = {t.name: t for t in tools}
                return tm["inc"](1)   # literal int — stays as 1, matches plan

        wrapper = PGASWrapper(
            agent=_LiteralAgent(),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
            force_var_args=True,
        )
        res = wrapper.run("go", context={"n": 0})
        self.assertTrue(res.accepted)
        self.assertEqual(res.output, 2)

    def test_wrong_var_name_triggers_guardrail(self):
        """force_var_args=True: a var name not matching the transition arg pattern
        causes a guardrail (strict pattern mismatch → no enabled transition)."""
        plan = _simple_plan()   # transition expects Var("n")

        class _WrongVarAgent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                tm = {t.name: t for t in tools}
                return tm["inc"]("$m")   # $m → Var("m"), which is not in σ

        wrapper = PGASWrapper(
            agent=_WrongVarAgent(),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
            force_var_args=True,
            on_guardrail="log",
        )
        # Var("m") cannot be resolved from sigma (only "n" is present) → guardrail
        res = wrapper.run("go", context={"n": 3})
        self.assertFalse(res.accepted)
        self.assertEqual(len(res.violations), 1)
        self.assertIn("GUARDRAIL", res.violations[0])


class TestPGASWrapperBaseAgent(unittest.TestCase):

    def test_base_agent_subclass(self):
        class MyAgent(BaseAgent):
            def __call__(self, prompt: str, tools: list[Tool]) -> Any:
                return f"answered: {prompt}"

        plan = _simple_plan()
        wrapper = PGASWrapper(
            agent=MyAgent(),
            plan=plan,
            tools=[Tool("inc", "Increment", lambda x: x + 1)],
        )
        res = wrapper.run("hello")
        self.assertEqual(res.output, "answered: hello")


if __name__ == "__main__":
    unittest.main()
