"""Tests for plan_serializer: JSON ↔ PlanDef ↔ DSL text.

Covers json_to_plan_defs() (JSON parsing), plandef_to_dsl() (DSL generation),
and the round-trip property: json → PlanDef → DSL → parse_plans() succeeds.

Run from repo root:
    python -m pytest tests/test_plan_serializer.py -v
"""
from __future__ import annotations

import json

import pytest

from soteria.utils.plan_serializer import json_to_plan_defs, plandef_to_dsl
from soteria.utils.schemas import (
    ForeachDef, LLMEvalDef, LLMEvalOutputDef,
    PlanDef, SubPlanCallDef, TransitionDef,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _minimal_plan(**overrides) -> dict:
    """Return a minimal valid plan dict, with overrides applied."""
    plan = {
        "name": "test_plan",
        "input_names": ["x"],
        "variables": {"x": "int"},
        "states": ["s0", "done"],
        "accepting": ["done"],
        "halting": [],
        "transitions": [
            {
                "src": "s0",
                "dst": "done",
                "action": "noop",
                "args": [],
                "guard": None,
                "update": {},
            }
        ],
    }
    plan.update(overrides)
    return plan


def _wrap_plans(*plans) -> dict:
    return {"plans": list(plans)}


def _parse_one(plan_dict: dict) -> PlanDef:
    """Parse a single plan dict → PlanDef."""
    defs = json_to_plan_defs(_wrap_plans(plan_dict))
    return list(defs.values())[0]


# ===================================================================
# JSON → PlanDef (json_to_plan_defs)
# ===================================================================

class TestJsonToPlanDefs:
    """Tests for the JSON → PlanDef parsing stage."""

    def test_plans_wrapper(self):
        plans = json_to_plan_defs(_wrap_plans(_minimal_plan()))
        assert "test_plan" in plans

    def test_bare_list(self):
        plans = json_to_plan_defs([_minimal_plan()])
        assert "test_plan" in plans

    def test_single_object(self):
        plans = json_to_plan_defs(_minimal_plan())
        assert "test_plan" in plans

    def test_json_string_input(self):
        plans = json_to_plan_defs(json.dumps(_wrap_plans(_minimal_plan())))
        assert "test_plan" in plans

    def test_markdown_fenced_json(self):
        raw = "```json\n" + json.dumps(_wrap_plans(_minimal_plan())) + "\n```"
        plans = json_to_plan_defs(raw)
        assert "test_plan" in plans

    def test_duplicate_plan_name_raises(self):
        p = _minimal_plan()
        with pytest.raises(ValueError, match="Duplicate plan name"):
            json_to_plan_defs(_wrap_plans(p, p))

    def test_invalid_top_level_raises(self):
        with pytest.raises(ValueError, match="Expected JSON"):
            json_to_plan_defs({"unknown_key": 42})

    def test_plans_not_list_raises(self):
        with pytest.raises(ValueError, match="must be a JSON array"):
            json_to_plan_defs({"plans": "not_a_list"})

    def test_plan_element_not_dict_raises(self):
        with pytest.raises(ValueError, match="must be a JSON object"):
            json_to_plan_defs({"plans": ["not_a_dict"]})

    def test_missing_name_raises(self):
        with pytest.raises(ValueError, match="missing required 'name'"):
            json_to_plan_defs({"plans": [{"input_names": []}]})

    def test_transition_missing_src_raises(self):
        p = _minimal_plan()
        p["transitions"] = [{"dst": "done", "action": "noop", "args": []}]
        with pytest.raises(ValueError, match="missing 'src'"):
            _parse_one(p)

    def test_transition_missing_dst_raises(self):
        p = _minimal_plan()
        p["transitions"] = [{"src": "s0", "action": "noop", "args": []}]
        with pytest.raises(ValueError, match="missing 'dst'"):
            _parse_one(p)


class TestStateInference:
    """When states is empty/absent, _parse_plan_dict infers from transitions."""

    def test_inferred_from_transitions(self):
        p = _minimal_plan(states=[])
        pdef = _parse_one(p)
        # src states appear first in order, then dst-only states
        assert pdef.states[0] == "s0"
        assert "done" in pdef.states

    def test_inferred_includes_terminal_states(self):
        p = _minimal_plan(
            states=[],
            halting=["error"],
            transitions=[
                {"src": "s0", "dst": "done", "action": "noop", "args": [],
                 "guard": "x > 0", "update": {}},
                {"src": "s0", "dst": "error", "action": "noop", "args": [],
                 "guard": "otherwise", "update": {}},
            ],
        )
        pdef = _parse_one(p)
        assert "error" in pdef.states
        assert "done" in pdef.states

    def test_initial_state_is_first(self):
        p = _minimal_plan(states=[])
        pdef = _parse_one(p)
        assert pdef.initial_state == "s0"


class TestTransitionParsing:
    """Tests for parsing individual transition types from JSON."""

    def test_simple_tool_call(self):
        p = _minimal_plan(transitions=[
            {
                "src": "s0", "dst": "done",
                "action": "get_data",
                "args": [{"var": "x"}, {"literal": "hello"}],
                "update": {"result": "$__result__"},
            }
        ])
        pdef = _parse_one(p)
        t = pdef.transitions[0]
        assert t.action == "get_data"
        assert t.args == [{"var": "x"}, {"literal": "hello"}]
        assert t.update == {"result": "$__result__"}

    def test_noop_with_guard(self):
        p = _minimal_plan(transitions=[
            {
                "src": "s0", "dst": "done",
                "action": "noop", "args": [],
                "guard": "x > 0", "update": {},
            }
        ])
        pdef = _parse_one(p)
        t = pdef.transitions[0]
        assert t.action == "noop"
        assert t.guard == "x > 0"

    def test_llm_eval_parsed(self):
        p = _minimal_plan(
            variables={"x": "int", "chosen": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {},
                "llm_eval_def": {
                    "outputs": [{"name": "chosen", "type": "str"}],
                    "args": ["x"],
                    "hint": "Pick a value",
                    "ensures": "chosen != ''",
                    "retries": 5,
                    "model": "gpt-4o",
                },
            }],
        )
        pdef = _parse_one(p)
        t = pdef.transitions[0]
        assert t.llm_eval_def is not None
        assert t.llm_eval_def.outputs[0].name == "chosen"
        assert t.llm_eval_def.retries == 5
        assert t.llm_eval_def.model == "gpt-4o"
        assert t.llm_eval_def.hint == "Pick a value"

    def test_llm_eval_bad_outputs_raises(self):
        p = _minimal_plan(transitions=[{
            "src": "s0", "dst": "done",
            "action": "$llm_eval", "args": [],
            "update": {},
            "llm_eval_def": {
                "outputs": "not_a_list",
                "args": [], "hint": "h", "ensures": "true",
            },
        }])
        with pytest.raises(ValueError, match="outputs must be a list"):
            _parse_one(p)

    def test_foreach_parsed(self):
        p = _minimal_plan(
            variables={"x": "list[int]", "results": "list[int]"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$foreach", "args": [],
                "update": {},
                "foreach_def": {
                    "elem_var": "elem",
                    "list_expr": "x",
                    "elem_guard": "elem > 0",
                    "action": "process",
                    "args": [{"var": "elem"}],
                    "result_var": "results",
                },
            }],
        )
        pdef = _parse_one(p)
        fd = pdef.transitions[0].foreach_def
        assert fd is not None
        assert fd.elem_var == "elem"
        assert fd.list_expr == "x"
        assert fd.elem_guard == "elem > 0"
        assert fd.result_var == "results"

    def test_invoke_parsed(self):
        p = _minimal_plan(
            states=["s0", "done", "failed"],
            halting=["failed"],
            transitions=[
                {
                    "src": "s0", "dst": "done",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {"r": "$__result__"},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "accepted",
                    "invoke_output_bindings": ["r"],
                },
                {
                    "src": "s0", "dst": "failed",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "halted",
                },
            ],
        )
        pdef = _parse_one(p)
        accepted = [t for t in pdef.transitions if t.invoke_outcome == "accepted"]
        halted = [t for t in pdef.transitions if t.invoke_outcome == "halted"]
        assert len(accepted) == 1
        assert len(halted) == 1
        assert accepted[0].sub_plan_call.plan_name == "sub"
        assert accepted[0].invoke_output_bindings == ["r"]


class TestPlanDefFields:
    """Tests for non-transition PlanDef fields parsed from JSON."""

    def test_requires_ensures(self):
        p = _minimal_plan(
            requires=["x > 0"],
            ensures=["x > 0"],
        )
        pdef = _parse_one(p)
        assert pdef.requires == ["x > 0"]
        assert pdef.ensures == ["x > 0"]

    def test_outputs(self):
        p = _minimal_plan(outputs={"y": "int"})
        pdef = _parse_one(p)
        assert pdef.outputs == {"y": "int"}

    def test_uses(self):
        p = _minimal_plan(uses=["sub_plan_a", "sub_plan_b"])
        pdef = _parse_one(p)
        assert pdef.uses == ["sub_plan_a", "sub_plan_b"]

    def test_initial_ctx_stringified(self):
        p = _minimal_plan(initial_ctx={"x": 42})
        pdef = _parse_one(p)
        assert pdef.initial_ctx == {"x": "42"}

    def test_multiple_plans(self):
        p1 = _minimal_plan(name="plan_a")
        p2 = _minimal_plan(name="plan_b")
        defs = json_to_plan_defs(_wrap_plans(p1, p2))
        assert set(defs.keys()) == {"plan_a", "plan_b"}


# ===================================================================
# PlanDef → DSL text (plandef_to_dsl)
# ===================================================================

class TestPlanDefToDsl:
    """Tests for DSL text generation from PlanDef objects."""

    def test_minimal_plan(self):
        pdef = _parse_one(_minimal_plan())
        dsl = plandef_to_dsl({"test_plan": pdef})
        assert "plan test_plan {" in dsl
        assert "accepting done" in dsl
        assert "goto done" in dsl

    def test_inputs_block(self):
        p = _minimal_plan(
            input_names=["x", "y"],
            variables={"x": "int", "y": "str"},
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "inputs {" in dsl
        assert "x: int" in dsl
        assert "y: str" in dsl

    def test_input_with_initial_value(self):
        p = _minimal_plan(
            input_names=["x"],
            variables={"x": "int"},
            initial_ctx={"x": 42},
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "x: int = 42" in dsl

    def test_vars_block(self):
        p = _minimal_plan(
            variables={"x": "int", "tmp": "str"},
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "vars {" in dsl
        assert "tmp: str" in dsl

    def test_outputs_block(self):
        p = _minimal_plan(
            variables={"x": "int", "result": "str"},
            outputs={"result": "str"},
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "outputs {" in dsl
        assert "result: str" in dsl

    def test_uses_line(self):
        p = _minimal_plan(uses=["sub_a", "sub_b"])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "uses sub_a, sub_b" in dsl

    def test_requires_block(self):
        p = _minimal_plan(requires=["x > 0", "x < 100"])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "requires {" in dsl
        assert "x > 0" in dsl
        assert "x < 100" in dsl

    def test_ensures_block(self):
        p = _minimal_plan(ensures=["x == 42"])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "ensures {" in dsl
        assert "x == 42" in dsl

    def test_halting_declaration(self):
        p = _minimal_plan(
            states=["s0", "done", "err"],
            halting=["err"],
            transitions=[
                {"src": "s0", "dst": "done", "action": "noop", "args": [],
                 "guard": "x > 0", "update": {}},
                {"src": "s0", "dst": "err", "action": "noop", "args": [],
                 "guard": "otherwise", "update": {}},
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "halting err" in dsl

    def test_terminal_state_without_transitions_skipped(self):
        """Terminal states with no outgoing transitions don't get empty blocks."""
        p = _minimal_plan()
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        # "done" is accepting and has no outgoing transitions — no "done {" block
        lines = dsl.split("\n")
        assert not any(line.strip().startswith("done {") for line in lines)


class TestDslToolCalls:
    """Tests for serialization of simple tool call transitions."""

    def test_call_with_var_arg(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "get_data",
             "args": [{"var": "x"}], "update": {"r": "$__result__"}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call get_data(x)" in dsl
        assert "r = $__result__" in dsl

    def test_call_with_literal_string_arg(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "do_thing",
             "args": [{"literal": "hello"}], "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call do_thing('hello')" in dsl

    def test_call_with_literal_int_arg(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "do_thing",
             "args": [{"literal": 42}], "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call do_thing(42)" in dsl

    def test_call_with_literal_bool_arg(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "do_thing",
             "args": [{"literal": True}], "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call do_thing(true)" in dsl

    def test_call_with_mixed_args(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "do_thing",
             "args": [{"var": "x"}, {"literal": "hello"}, {"literal": 5}],
             "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call do_thing(x, 'hello', 5)" in dsl

    def test_noop_no_call_emitted(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "noop", "args": [],
             "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call" not in dsl
        assert "goto done" in dsl


class TestDslGuards:
    """Tests for serialization of guarded transitions."""

    def test_guarded_arm(self):
        p = _minimal_plan(
            states=["s0", "a", "b"],
            accepting=["a", "b"],
            transitions=[
                {"src": "s0", "dst": "a", "action": "noop", "args": [],
                 "guard": "x > 0", "update": {}},
                {"src": "s0", "dst": "b", "action": "noop", "args": [],
                 "guard": "otherwise", "update": {}},
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "x > 0 => {" in dsl
        assert "otherwise => {" in dsl

    def test_unguarded_arm(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "noop", "args": [],
             "guard": None, "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        # Should have a brace block without "=>"
        lines = [l.strip() for l in dsl.split("\n")]
        # Find the s0 state block — it should contain a bare "{" arm (no =>)
        in_s0 = False
        found_bare_brace = False
        for line in lines:
            if line.startswith("s0 {"):
                in_s0 = True
            elif in_s0 and line == "{":
                found_bare_brace = True
                break
        assert found_bare_brace


class TestDslLlmEval:
    """Tests for serialization of llm_eval transitions."""

    def test_single_output_llm_eval(self):
        p = _minimal_plan(
            variables={"x": "int", "chosen": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"chosen": "$__result__"},
                "llm_eval_def": {
                    "outputs": [{"name": "chosen", "type": "str"}],
                    "args": ["x"],
                    "hint": "Pick something",
                    "ensures": "chosen != ''",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "llm_eval chosen: str = infer(x)" in dsl
        assert "hint 'Pick something'" in dsl
        assert "ensures {" in dsl
        assert "chosen != ''" in dsl
        assert "goto done" in dsl

    def test_multi_output_llm_eval(self):
        p = _minimal_plan(
            variables={"x": "int", "a": "str", "b": "int"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"a": "$__result__._f_a", "b": "$__result__._f_b"},
                "llm_eval_def": {
                    "outputs": [
                        {"name": "a", "type": "str"},
                        {"name": "b", "type": "int"},
                    ],
                    "args": ["x"],
                    "hint": "Compute a and b",
                    "ensures": "b > 0",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "llm_eval (a: str, b: int) = infer(x)" in dsl

    def test_llm_eval_implicit_output_update_suppressed(self):
        """The implicit output assignment should not appear as an extra update."""
        p = _minimal_plan(
            variables={"x": "int", "chosen": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"chosen": "$__result__"},
                "llm_eval_def": {
                    "outputs": [{"name": "chosen", "type": "str"}],
                    "args": ["x"],
                    "hint": "Pick",
                    "ensures": "true",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        # "chosen = $__result__" is implicit — should NOT appear as an update line
        lines = [l.strip() for l in dsl.split("\n")]
        assert "chosen = $__result__" not in lines

    def test_llm_eval_extra_update_preserved(self):
        """Non-implicit updates after llm_eval should appear."""
        p = _minimal_plan(
            variables={"x": "int", "chosen": "str", "count": "int"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"chosen": "$__result__", "count": "x + 1"},
                "llm_eval_def": {
                    "outputs": [{"name": "chosen", "type": "str"}],
                    "args": ["x"],
                    "hint": "Pick",
                    "ensures": "true",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "count = x + 1" in dsl

    def test_llm_eval_custom_retries(self):
        p = _minimal_plan(
            variables={"x": "int", "r": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"r": "$__result__"},
                "llm_eval_def": {
                    "outputs": [{"name": "r", "type": "str"}],
                    "args": ["x"],
                    "hint": "Go",
                    "ensures": "true",
                    "retries": 5,
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "retries 5" in dsl

    def test_llm_eval_default_retries_not_emitted(self):
        p = _minimal_plan(
            variables={"x": "int", "r": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"r": "$__result__"},
                "llm_eval_def": {
                    "outputs": [{"name": "r", "type": "str"}],
                    "args": ["x"],
                    "hint": "Go",
                    "ensures": "true",
                    "retries": 3,
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "retries" not in dsl

    def test_llm_eval_model_override(self):
        p = _minimal_plan(
            variables={"x": "int", "r": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"r": "$__result__"},
                "llm_eval_def": {
                    "outputs": [{"name": "r", "type": "str"}],
                    "args": ["x"],
                    "hint": "Go",
                    "ensures": "true",
                    "model": "gpt-4o",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "model 'gpt-4o'" in dsl

    def test_llm_eval_hint_with_apostrophe(self):
        p = _minimal_plan(
            variables={"x": "int", "r": "str"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$llm_eval", "args": [],
                "update": {"r": "$__result__"},
                "llm_eval_def": {
                    "outputs": [{"name": "r", "type": "str"}],
                    "args": ["x"],
                    "hint": "Select the user's preferred option",
                    "ensures": "true",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "hint 'Select the user\\'s preferred option'" in dsl


class TestDslForeach:
    """Tests for serialization of foreach transitions."""

    def test_foreach_basic(self):
        p = _minimal_plan(
            variables={"x": "list[int]", "results": "list[int]"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$foreach", "args": [],
                "update": {},
                "foreach_def": {
                    "elem_var": "elem",
                    "list_expr": "x",
                    "action": "process",
                    "args": [{"var": "elem"}],
                    "result_var": "results",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "foreach elem in x {" in dsl
        assert "call process(elem)" in dsl
        assert "results = $__foreach_results__" in dsl
        assert "goto done" in dsl

    def test_foreach_with_guard(self):
        p = _minimal_plan(
            variables={"x": "list[int]", "results": "list[int]"},
            transitions=[{
                "src": "s0", "dst": "done",
                "action": "$foreach", "args": [],
                "update": {},
                "foreach_def": {
                    "elem_var": "elem",
                    "list_expr": "x",
                    "elem_guard": "elem > 0",
                    "action": "process",
                    "args": [{"var": "elem"}],
                    "result_var": "results",
                },
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "foreach elem in x when elem > 0 {" in dsl


class TestDslInvoke:
    """Tests for serialization of invoke (sub-plan call) transitions."""

    def test_invoke_accepted_halted(self):
        p = _minimal_plan(
            states=["s0", "done", "failed"],
            halting=["failed"],
            transitions=[
                {
                    "src": "s0", "dst": "done",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "accepted",
                    "invoke_output_bindings": ["r"],
                },
                {
                    "src": "s0", "dst": "failed",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "halted",
                },
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "invoke sub(x) {" in dsl
        assert "accepted(r) => {" in dsl
        assert "halted => {" in dsl
        assert "goto done" in dsl
        assert "goto failed" in dsl

    def test_guarded_invoke(self):
        p = _minimal_plan(
            states=["s0", "done", "failed"],
            halting=["failed"],
            transitions=[
                {
                    "src": "s0", "dst": "done",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "guard": "x > 0",
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "accepted",
                    "invoke_output_bindings": ["r"],
                },
                {
                    "src": "s0", "dst": "failed",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "guard": "x > 0",
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "halted",
                },
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "x > 0 => {" in dsl
        assert "invoke sub(x) {" in dsl

    def test_invoke_deduplication(self):
        """Both accepted and halted branches of the same invoke produce one block."""
        p = _minimal_plan(
            states=["s0", "done", "failed"],
            halting=["failed"],
            transitions=[
                {
                    "src": "s0", "dst": "done",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "accepted",
                    "invoke_output_bindings": ["r"],
                },
                {
                    "src": "s0", "dst": "failed",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "halted",
                },
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        # "invoke sub" should appear exactly once
        assert dsl.count("invoke sub(x) {") == 1

    def test_invoke_with_update(self):
        p = _minimal_plan(
            states=["s0", "done", "failed"],
            halting=["failed"],
            transitions=[
                {
                    "src": "s0", "dst": "done",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {"result": "$__result__"},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "accepted",
                    "invoke_output_bindings": ["result"],
                },
                {
                    "src": "s0", "dst": "failed",
                    "action": "__invoke__sub",
                    "args": [{"var": "x"}],
                    "update": {},
                    "sub_plan_call": {"plan_name": "sub", "args": [{"var": "x"}]},
                    "invoke_outcome": "halted",
                },
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "result = $__result__" in dsl


# ===================================================================
# State validation in serialization
# ===================================================================

class TestStateValidation:
    """Tests for state consistency validation during serialization."""

    def test_undeclared_src_state_raises(self):
        pdef = PlanDef(
            name="bad",
            states=["s0", "done"],
            initial_state="s0",
            accepting=["done"],
            halting=[],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="ghost", dst="done", action="noop", args=[]),
            ],
            input_names=["x"],
        )
        with pytest.raises(ValueError, match="src state 'ghost'"):
            plandef_to_dsl({"bad": pdef})

    def test_undeclared_dst_state_raises(self):
        pdef = PlanDef(
            name="bad",
            states=["s0", "done"],
            initial_state="s0",
            accepting=["done"],
            halting=[],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="s0", dst="ghost", action="noop", args=[]),
            ],
            input_names=["x"],
        )
        with pytest.raises(ValueError, match="dst state 'ghost'"):
            plandef_to_dsl({"bad": pdef})

    def test_all_declared_states_pass(self):
        """No error when all transition states are properly declared."""
        pdef = PlanDef(
            name="ok",
            states=["s0", "s1", "done"],
            initial_state="s0",
            accepting=["done"],
            halting=[],
            variables={"x": "int"},
            transitions=[
                TransitionDef(src="s0", dst="s1", action="noop", args=[]),
                TransitionDef(src="s1", dst="done", action="noop", args=[]),
            ],
            input_names=["x"],
        )
        dsl = plandef_to_dsl({"ok": pdef})
        assert "plan ok {" in dsl


# ===================================================================
# Multi-state / ordering
# ===================================================================

class TestStateOrdering:
    """Tests for state block emission order and structure."""

    def test_state_blocks_follow_declared_order(self):
        p = _minimal_plan(
            states=["alpha", "beta", "gamma", "done"],
            transitions=[
                {"src": "alpha", "dst": "beta", "action": "noop", "args": [],
                 "update": {}},
                {"src": "beta", "dst": "gamma", "action": "noop", "args": [],
                 "update": {}},
                {"src": "gamma", "dst": "done", "action": "noop", "args": [],
                 "update": {}},
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        # State blocks should appear in the declared order
        alpha_pos = dsl.index("alpha {")
        beta_pos = dsl.index("beta {")
        gamma_pos = dsl.index("gamma {")
        assert alpha_pos < beta_pos < gamma_pos

    def test_multiple_transitions_from_same_state(self):
        p = _minimal_plan(
            states=["s0", "a", "b", "done"],
            accepting=["a", "b", "done"],
            transitions=[
                {"src": "s0", "dst": "a", "action": "noop", "args": [],
                 "guard": "x > 0", "update": {}},
                {"src": "s0", "dst": "b", "action": "noop", "args": [],
                 "guard": "x == 0", "update": {}},
                {"src": "s0", "dst": "done", "action": "noop", "args": [],
                 "guard": "otherwise", "update": {}},
            ],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "x > 0 => {" in dsl
        assert "x == 0 => {" in dsl
        assert "otherwise => {" in dsl


# ===================================================================
# Multi-plan serialization
# ===================================================================

class TestMultiPlan:
    """Tests for serializing multiple plans."""

    def test_two_plans(self):
        p1 = _minimal_plan(name="plan_a")
        p2 = _minimal_plan(name="plan_b")
        defs = json_to_plan_defs(_wrap_plans(p1, p2))
        dsl = plandef_to_dsl(defs)
        assert "plan plan_a {" in dsl
        assert "plan plan_b {" in dsl

    def test_plans_separated_by_blank_lines(self):
        p1 = _minimal_plan(name="plan_a")
        p2 = _minimal_plan(name="plan_b")
        defs = json_to_plan_defs(_wrap_plans(p1, p2))
        dsl = plandef_to_dsl(defs)
        # Plans should be separated by double newlines
        assert "\n\n" in dsl


# ===================================================================
# Full-example round-trip (matches plan_json_format.md example)
# ===================================================================

class TestFullExample:
    """Test the complete cancel_flight example from plan_json_format.md."""

    CANCEL_FLIGHT_JSON = {
        "plans": [{
            "name": "cancel_flight",
            "input_names": ["user_id", "reservation_id", "reason"],
            "variables": {
                "user_id": "str",
                "reservation_id": "str",
                "reason": "str",
                "reservation": "Reservation",
                "no_flown": "bool",
                "cancellation_result": "Reservation",
            },
            "initial_ctx": {},
            "outputs": {"cancellation_result": "Reservation"},
            "uses": [],
            "requires": ["user_id != ''", "reservation_id != ''", "reason != ''"],
            "ensures": [
                "cancellation_result.status == Optional_Literal.some('cancelled')"
            ],
            "accepting": ["done"],
            "halting": ["unauthorized", "already_flown", "not_permitted"],
            "states": [
                "lookup", "verify_owner", "check_flown",
                "done", "unauthorized", "already_flown", "not_permitted",
            ],
            "transitions": [
                {
                    "src": "lookup", "dst": "verify_owner",
                    "guard": None,
                    "action": "get_reservation_details",
                    "args": [{"var": "reservation_id"}],
                    "update": {"reservation": "$__result__"},
                },
                {
                    "src": "verify_owner", "dst": "unauthorized",
                    "guard": "reservation.user_id != user_id",
                    "action": "noop", "args": [], "update": {},
                },
                {
                    "src": "verify_owner", "dst": "check_flown",
                    "guard": "reservation.user_id == user_id AND seq_len(reservation.flights) >= 1",
                    "action": "check_no_flown",
                    "args": [{"var": "reservation"}],
                    "update": {"no_flown": "$__result__"},
                },
                {
                    "src": "verify_owner", "dst": "not_permitted",
                    "guard": "otherwise",
                    "action": "noop", "args": [], "update": {},
                },
                {
                    "src": "check_flown", "dst": "already_flown",
                    "guard": "no_flown == false",
                    "action": "noop", "args": [], "update": {},
                },
                {
                    "src": "check_flown", "dst": "done",
                    "guard": "otherwise",
                    "action": "cancel_reservation",
                    "args": [{"var": "reservation_id"}],
                    "update": {"cancellation_result": "$__result__"},
                },
            ],
        }]
    }

    def test_parse(self):
        plans = json_to_plan_defs(self.CANCEL_FLIGHT_JSON)
        assert "cancel_flight" in plans
        pdef = plans["cancel_flight"]
        assert pdef.initial_state == "lookup"
        assert len(pdef.transitions) == 6
        assert pdef.accepting == ["done"]
        assert set(pdef.halting) == {"unauthorized", "already_flown", "not_permitted"}

    def test_serialize(self):
        plans = json_to_plan_defs(self.CANCEL_FLIGHT_JSON)
        dsl = plandef_to_dsl(plans)
        assert "plan cancel_flight {" in dsl
        assert "call get_reservation_details(reservation_id)" in dsl
        assert "reservation = $__result__" in dsl
        assert "reservation.user_id != user_id => {" in dsl
        assert "call check_no_flown(reservation)" in dsl
        assert "call cancel_reservation(reservation_id)" in dsl
        assert "accepting done" in dsl
        assert "halting unauthorized" in dsl

    def test_all_states_serialized(self):
        """Every non-terminal state with transitions gets a state block."""
        plans = json_to_plan_defs(self.CANCEL_FLIGHT_JSON)
        dsl = plandef_to_dsl(plans)
        assert "lookup {" in dsl
        assert "verify_owner {" in dsl
        assert "check_flown {" in dsl


# ===================================================================
# Edge cases
# ===================================================================

class TestEdgeCases:
    """Edge cases and corner scenarios."""

    def test_string_literal_with_escaped_quotes(self):
        p = _minimal_plan(transitions=[
            {"src": "s0", "dst": "done", "action": "do_thing",
             "args": [{"literal": "it's"}], "update": {}},
        ])
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "call do_thing('it\\'s')" in dsl

    def test_empty_transitions(self):
        """A plan with no transitions still serializes."""
        pdef = PlanDef(
            name="empty",
            states=["s0"],
            initial_state="s0",
            accepting=["s0"],
            halting=[],
            variables={},
            transitions=[],
            input_names=[],
        )
        dsl = plandef_to_dsl({"empty": pdef})
        assert "plan empty {" in dsl
        assert "accepting s0" in dsl

    def test_update_expr_preserved(self):
        """Complex update expressions are preserved verbatim."""
        p = _minimal_plan(
            variables={"x": "int", "count": "int"},
            transitions=[{
                "src": "s0", "dst": "done", "action": "noop", "args": [],
                "update": {"count": "x + 1"},
            }],
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        assert "count = x + 1" in dsl

    def test_vars_exclude_inputs_and_outputs(self):
        """The vars block should not contain inputs or outputs."""
        p = _minimal_plan(
            input_names=["x"],
            variables={"x": "int", "tmp": "str", "result": "bool"},
            outputs={"result": "bool"},
        )
        pdef = _parse_one(p)
        dsl = plandef_to_dsl({"p": pdef})
        # "tmp" should be in vars block
        assert "vars {" in dsl
        # Check that the vars block only contains tmp
        lines = dsl.split("\n")
        vars_lines = []
        in_vars = False
        for line in lines:
            s = line.strip()
            if s == "vars {":
                in_vars = True
            elif in_vars and s == "}":
                break
            elif in_vars:
                vars_lines.append(s)
        assert len(vars_lines) == 1
        assert "tmp: str" in vars_lines[0]
