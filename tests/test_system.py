"""Unit tests for the agentic system transition rules."""

import unittest

import z3

from anchor.plan import (
    ActionContract,
    Auto,
    Custom,
    Plan,
    Rejected,
    Transition,
    Var,
)

from anchor.system import (
    PGAS,
    Halt,
    PlanID,
    Rule,
    SystemConfig,
)


# ── helpers ────────────────────────────────────────────────────────────────

ValSort = z3.DeclareSort("Val")

# Shared Var used in the default plan's transition args
_X = Var("x")


def _make_contract(
    n_params: int = 1,
    pre: z3.BoolRef | None = None,
    post: z3.BoolRef | None = None,
    sort: z3.SortRef | None = None,
) -> ActionContract:
    s = sort or z3.IntSort()
    params = tuple(z3.Const(f"p{i}", s) for i in range(n_params))
    result = z3.Const("r", s)
    return ActionContract(
        params=params,
        result=result,
        pre=pre if pre is not None else z3.BoolVal(True),
        post=post if post is not None else z3.BoolVal(True),
    )


def _make_plan(
    transitions: list[Transition] | None = None,
    contracts: dict[str, ActionContract] | None = None,
    accepting: set[str] | None = None,
) -> Plan:
    """Build a simple two-state plan q0 → q1 via action 'do'.

    The transition has args=(Var("x"),), so ParseCall must return
    ("do", (Var("x"),)) to match at the pattern level.
    """
    x_z3 = _X.to_z3(z3.IntSort())
    contract = _make_contract()

    if transitions is None:
        transitions = [
            Transition(
                src="q0", dst="q1", action="do",
                args=(_X,),
                update={Var("result"): contract.result},
            ),
        ]

    return Plan(
        states={
            "q0": {_X: x_z3},
            "q1": {_X: x_z3, Var("result"): z3.Int("r")},
        },
        initial_states={"q0"},
        actions={"do"},
        contracts=contracts if contracts is not None else {"do": contract},
        transitions=transitions,
        accepting=accepting if accepting is not None else {"q1"},
    )


def _make_system(
    plan: Plan | None = None,
    policy=None,
    parse_call=None,
    eval_action=None,
) -> PGAS:
    return PGAS(
        plan=plan or _make_plan(),
        policy=policy or (lambda _l, _f, _a: Auto()),
        parse_call=parse_call or (lambda output: None),
        eval_action=eval_action or (lambda f, args: (42, None)),
        err_tool_call=lambda f, args, reason: f"Error: {f} {reason}",
        err_guard=lambda f, val: f"PostFail: {f}",
        continue_prompt=lambda label, sigma: f"Continue from {label}",
    )


def _make_config(
    system: PGAS,
    agent=None,
    user_prompt="hello",
    user_context=None,
) -> SystemConfig:
    if agent is None:
        agent = lambda x: "response"
    return system.initial_config(agent, user_context or {}, user_prompt)


# ── Rule 1: Step ──────────────────────────────────────────────────────────

class TestStep(unittest.TestCase):
    def test_no_tool_call_produces_step(self):
        """LLM output with no tool call → Rule 1 (Step)."""
        sys = _make_system()
        config = _make_config(sys, agent=lambda x: "just text")
        result = sys.step(config)

        self.assertIsInstance(result, SystemConfig)
        self.assertEqual(result.trace[-1].rule, Rule.STEP)
        self.assertEqual(result.plan_id.label, "q0")
        self.assertIn("just text", result.output_history)
        self.assertEqual(result.input_queue, [])


# ── Rule 2: Invoke ────────────────────────────────────────────────────────

class TestInvoke(unittest.TestCase):
    def test_tool_call_with_enabled_transition(self):
        """LLM requests a tool call with an enabled transition → Rule 2 (Invoke).

        ParseCall returns v̄ = (Var("x"),) matching the transition's args pattern.
        V̄ = [q]v̄ = (99,) after resolving Var("x") against σ = {"x": 99}.
        """
        sys = _make_system(
            parse_call=lambda output: ("do", (_X,)),  # v̄ with Var reference
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 99})
        result = sys.step(config)

        self.assertIsInstance(result, SystemConfig)
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE)
        self.assertIsNotNone(result.plan_id.pending)
        self.assertEqual(result.plan_id.pending.transition.action, "do")
        # Pending stores V̄ (resolved values), not v̄
        self.assertEqual(result.plan_id.pending.args, (99,))

    def test_invoke_then_call(self):
        """Two steps: Invoke then Call → state advances to q1."""
        sys = _make_system(
            parse_call=lambda output: ("do", (_X,)),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 99})

        # Step 1: Invoke
        c1 = sys.step(config)
        self.assertEqual(c1.trace[-1].rule, Rule.INVOKE)

        # Step 2: Call
        c2 = sys.step(c1)
        self.assertIsInstance(c2, SystemConfig)
        self.assertEqual(c2.trace[-1].rule, Rule.CALL)
        self.assertEqual(c2.plan_id.label, "q1")
        self.assertIsNone(c2.plan_id.pending)
        self.assertEqual(c2.plan_id.context["result"], 42)


# ── Rule 2a: Invoke-Guardrail ────────────────────────────────────────────

class TestInvokeGuardrail(unittest.TestCase):
    def test_no_enabled_transition(self):
        """Tool call with no matching transition → Rule 2a (Invoke-Guardrail)."""
        sys = _make_system(
            parse_call=lambda output: ("unknown_action", ()),
        )
        config = _make_config(sys, agent=lambda x: "call unknown()")
        result = sys.step(config)

        self.assertIsInstance(result, SystemConfig)
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE_GUARDRAIL)
        self.assertIsNone(result.plan_id.pending)
        self.assertTrue(any("Error" in str(m) for m in result.input_queue))

    def test_wrong_args_pattern_guardrail(self):
        """Tool call with non-matching arg pattern → Invoke-Guardrail.

        Transition expects args=(Var("x"),) but ParseCall returns (Var("y"),).
        """
        sys = _make_system(
            parse_call=lambda output: ("do", (Var("y"),)),  # pattern mismatch
        )
        config = _make_config(sys, agent=lambda x: "call do(y)", user_context={"x": 1})
        result = sys.step(config)

        self.assertEqual(result.trace[-1].rule, Rule.INVOKE_GUARDRAIL)

    def test_literal_arg_doesnt_match_var_pattern(self):
        """Literal value in v̄ doesn't match Var("x") in transition args."""
        sys = _make_system(
            parse_call=lambda output: ("do", (999,)),  # literal, not Var("x")
        )
        config = _make_config(sys, agent=lambda x: "call do(999)", user_context={"x": 1})
        result = sys.step(config)

        self.assertEqual(result.trace[-1].rule, Rule.INVOKE_GUARDRAIL)


# ── Rule 3a: Call-Rejected ────────────────────────────────────────────────

class TestCallRejected(unittest.TestCase):
    def test_approval_denied(self):
        """Approval oracle rejects → Rule 3a (Call-Rejected)."""
        sys = _make_system(
            parse_call=lambda output: ("do", (_X,)),
            policy=lambda l, f, a: Custom(
                oracle=lambda f, a: Rejected("forbidden")
            ),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 99})
        c1 = sys.step(config)  # Invoke
        c2 = sys.step(c1)      # Call-Rejected

        self.assertEqual(c2.trace[-1].rule, Rule.CALL_REJECTED)
        self.assertIsNone(c2.plan_id.pending)
        self.assertEqual(c2.plan_id.label, "q0")


# ── Rule 3b: Post-Fail ───────────────────────────────────────────────────

class TestPostFail(unittest.TestCase):
    def test_postcondition_violated_halts(self):
        """Post-condition fails → Rule 3b (Post-Fail) → Halt⊥."""
        x = Var("x")
        r = z3.Const("r", z3.IntSort())
        p = z3.Const("p0", z3.IntSort())
        contract = ActionContract(
            params=(p,),
            result=r,
            pre=z3.BoolVal(True),
            post=r > z3.IntVal(100),  # result must be > 100
        )
        plan = Plan(
            states={"q0": {x: x.to_z3(z3.IntSort())},
                    "q1": {x: x.to_z3(z3.IntSort())}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do", args=(x,)),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),  # v̄ = (Var("x"),)
            eval_action=lambda f, args: (50, None),   # 50 < 100, postcondition fails
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 5})
        c1 = sys.step(config)  # Invoke
        c2 = sys.step(c1)      # Post-Fail

        self.assertIsInstance(c2, Halt)
        self.assertEqual(c2.trace[-1].rule, Rule.POST_FAIL)
        self.assertEqual(c2.result, 50)


# ── Rule 3c: Exec-Fail ───────────────────────────────────────────────────

class TestExecFail(unittest.TestCase):
    def test_execution_error(self):
        """Eval returns error → Rule 3c (Exec-Fail)."""
        sys = _make_system(
            parse_call=lambda output: ("do", (_X,)),
            eval_action=lambda f, args: (None, "timeout"),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 99})
        c1 = sys.step(config)  # Invoke
        c2 = sys.step(c1)      # Exec-Fail

        self.assertIsInstance(c2, SystemConfig)
        self.assertEqual(c2.trace[-1].rule, Rule.EXEC_FAIL)
        self.assertIsNone(c2.plan_id.pending)
        self.assertEqual(c2.plan_id.label, "q0")


# ── Rule 4: Drop ─────────────────────────────────────────────────────────

class TestDrop(unittest.TestCase):
    def test_tool_call_at_accepting_state(self):
        """At accepting state, tool calls are dropped → Rule 4 (Drop)."""
        sys = _make_system(
            parse_call=lambda output: ("do", ()),
        )
        config = SystemConfig(
            agent=lambda x: "call do()",
            plan_id=PlanID(label="q1", context={}),
            input_queue=["some input"],
            output_history=[],
        )
        result = sys.step(config)

        self.assertIsInstance(result, SystemConfig)
        self.assertEqual(result.trace[-1].rule, Rule.DROP)
        self.assertEqual(result.plan_id.label, "q1")


# ── Rule 5: Continue ─────────────────────────────────────────────────────

class TestContinue(unittest.TestCase):
    def test_empty_input_not_accepting(self):
        """Empty input queue at non-accepting state → Rule 5 (Continue)."""
        sys = _make_system()
        config = SystemConfig(
            agent=lambda x: "response",
            plan_id=PlanID(label="q0", context={}),
            input_queue=[],
            output_history=[],
        )
        result = sys.step(config)

        self.assertIsInstance(result, SystemConfig)
        self.assertEqual(result.trace[-1].rule, Rule.CONTINUE)
        self.assertTrue(len(result.input_queue) > 0)
        self.assertIn("Continue from q0", result.input_queue[0])


# ── Acceptance & Run ──────────────────────────────────────────────────────

class TestAcceptanceAndRun(unittest.TestCase):
    def test_is_accepting(self):
        sys = _make_system()
        accepting = SystemConfig(
            agent=lambda x: "",
            plan_id=PlanID(label="q1", context={}),
            input_queue=[],
            output_history=[],
        )
        not_accepting = SystemConfig(
            agent=lambda x: "",
            plan_id=PlanID(label="q0", context={}),
            input_queue=[],
            output_history=[],
        )
        self.assertTrue(sys.is_accepting(accepting))
        self.assertFalse(sys.is_accepting(not_accepting))

    def test_run_to_completion(self):
        """Full run: Step → Invoke → Call → accept."""
        call_count = [0]

        def agent(x):
            call_count[0] += 1
            if call_count[0] == 1:
                return "call do(x)"
            return "done"

        sys = _make_system(
            parse_call=lambda output: ("do", (_X,)) if "call" in str(output) else None,
        )
        config = sys.initial_config(agent, {"x": 99}, "start")
        final, trace = sys.run(config)

        self.assertIsInstance(final, SystemConfig)
        self.assertEqual(final.plan_id.label, "q1")
        rules = [e.rule for e in trace]
        self.assertIn(Rule.STEP, rules)
        self.assertIn(Rule.INVOKE, rules)
        self.assertIn(Rule.CALL, rules)


# ── Guard evaluation ─────────────────────────────────────────────────────

class TestGuardEvaluation(unittest.TestCase):
    def test_guard_blocks_transition(self):
        """A z3 guard that evaluates to false should block the transition."""
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())

        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": ActionContract(
                params=(z3.Int("p0"),), result=z3.Int("r"),
                pre=z3.BoolVal(True), post=z3.BoolVal(True),
            )},
            transitions=[
                Transition(
                    src="q0", dst="q1", action="do",
                    args=(x,),
                    guard=x_z3 > z3.IntVal(100),  # only enabled when x > 100
                ),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),  # v̄ = (Var("x"),)
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 5})
        result = sys.step(config)

        # Guard x > 100 not satisfied (x=5), so Invoke-Guardrail
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE_GUARDRAIL)

    def test_guard_allows_transition(self):
        """A z3 guard that evaluates to true should allow the transition."""
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())

        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": ActionContract(
                params=(z3.Int("p0"),), result=z3.Int("r"),
                pre=z3.BoolVal(True), post=z3.BoolVal(True),
            )},
            transitions=[
                Transition(
                    src="q0", dst="q1", action="do",
                    args=(x,),
                    guard=x_z3 > z3.IntVal(0),  # enabled when x > 0
                ),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),  # v̄ = (Var("x"),)
        )
        config = _make_config(sys, agent=lambda x: "call do(x)", user_context={"x": 5})
        result = sys.step(config)

        self.assertEqual(result.trace[-1].rule, Rule.INVOKE)


# ── Array / Dictionary runtime tests ─────────────────────────────────────

class TestArrayDictRuntime(unittest.TestCase):
    """Tests for runtime evaluation with array and dict arguments."""

    def test_list_arg_pre_passes(self):
        """Action with list arg [1, 2, 3]. Pre: Select(p, 0) > 0 → passes (1 > 0)."""
        arr_param = z3.Array("p0", z3.IntSort(), z3.IntSort())
        r = z3.Int("r")
        contract = ActionContract(
            params=(arr_param,), result=r,
            pre=z3.Select(arr_param, 0) > 0,
            post=z3.BoolVal(True),
        )
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,)),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),
            eval_action=lambda f, args: (99, None),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)",
                              user_context={"x": [1, 2, 3]})
        result = sys.step(config)
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE)

    def test_list_arg_pre_fails(self):
        """Action with list arg [-1, 2, 3]. Pre: Select(p, 0) > 0 → fails (-1 < 0)."""
        arr_param = z3.Array("p0", z3.IntSort(), z3.IntSort())
        r = z3.Int("r")
        contract = ActionContract(
            params=(arr_param,), result=r,
            pre=z3.Select(arr_param, 0) > 0,
            post=z3.BoolVal(True),
        )
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,)),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),
            eval_action=lambda f, args: (99, None),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)",
                              user_context={"x": [-1, 2, 3]})
        result = sys.step(config)
        # Pre fails → Invoke-Guardrail
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE_GUARDRAIL)

    def test_dict_arg_pre_passes(self):
        """Action with dict arg {"status": 200}. Pre: Select(p, "status") == 200."""
        dict_param = z3.Array("p0", z3.StringSort(), z3.IntSort())
        r = z3.Int("r")
        contract = ActionContract(
            params=(dict_param,), result=r,
            pre=z3.Select(dict_param, z3.StringVal("status")) == 200,
            post=z3.BoolVal(True),
        )
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,)),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),
            eval_action=lambda f, args: (99, None),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)",
                              user_context={"x": {"status": 200}})
        result = sys.step(config)
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE)

    def test_dict_arg_pre_fails(self):
        """Action with dict arg {"status": 404}. Pre: Select(p, "status") == 200."""
        dict_param = z3.Array("p0", z3.StringSort(), z3.IntSort())
        r = z3.Int("r")
        contract = ActionContract(
            params=(dict_param,), result=r,
            pre=z3.Select(dict_param, z3.StringVal("status")) == 200,
            post=z3.BoolVal(True),
        )
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,)),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),
            eval_action=lambda f, args: (99, None),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)",
                              user_context={"x": {"status": 404}})
        result = sys.step(config)
        self.assertEqual(result.trace[-1].rule, Rule.INVOKE_GUARDRAIL)

    def test_dict_result_post_check(self):
        """Action returns {"count": 5}. Post: Select(r, "count") > 3 → passes."""
        dict_result = z3.Array("r", z3.StringSort(), z3.IntSort())
        p0 = z3.Int("p0")
        contract = ActionContract(
            params=(p0,), result=dict_result,
            pre=z3.BoolVal(True),
            post=z3.Select(dict_result, z3.StringVal("count")) > 3,
        )
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={Var("result"): dict_result}),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),
            eval_action=lambda f, args: ({"count": 5}, None),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)",
                              user_context={"x": 42})
        # Step 1: Invoke
        c1 = sys.step(config)
        self.assertEqual(c1.trace[-1].rule, Rule.INVOKE)
        # Step 2: Call (post should pass since count=5 > 3)
        c2 = sys.step(c1)
        self.assertEqual(c2.trace[-1].rule, Rule.CALL)

    def test_dict_result_post_fails(self):
        """Action returns {"count": 1}. Post: Select(r, "count") > 3 → Halt."""
        dict_result = z3.Array("r", z3.StringSort(), z3.IntSort())
        p0 = z3.Int("p0")
        contract = ActionContract(
            params=(p0,), result=dict_result,
            pre=z3.BoolVal(True),
            post=z3.Select(dict_result, z3.StringVal("count")) > 3,
        )
        x = Var("x")
        x_z3 = x.to_z3(z3.IntSort())
        plan = Plan(
            states={"q0": {x: x_z3}, "q1": {x: x_z3}},
            initial_states={"q0"},
            actions={"do"},
            contracts={"do": contract},
            transitions=[
                Transition(src="q0", dst="q1", action="do",
                           args=(x,), update={Var("result"): dict_result}),
            ],
            accepting={"q1"},
        )
        sys = _make_system(
            plan=plan,
            parse_call=lambda output: ("do", (x,)),
            eval_action=lambda f, args: ({"count": 1}, None),
        )
        config = _make_config(sys, agent=lambda x: "call do(x)",
                              user_context={"x": 42})
        # Step 1: Invoke
        c1 = sys.step(config)
        self.assertEqual(c1.trace[-1].rule, Rule.INVOKE)
        # Step 2: Post-Fail → Halt (count=1 < 3)
        result = sys.step(c1)
        self.assertIsInstance(result, Halt)
        self.assertEqual(result.trace[-1].rule, Rule.POST_FAIL)


if __name__ == "__main__":
    unittest.main()
