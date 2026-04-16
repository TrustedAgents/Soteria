"""Tests for JSON v2 plan format parser."""

import pytest
from soteria.utils.plan_serializer_v2 import (
    is_v2_format,
    json_v2_to_plan_defs,
    _normalize_args,
    _normalize_update,
)


class TestFormatDetection:
    """Tests for v2 format detection."""

    def test_detect_v2_states_dict(self):
        """v2 format has states as a dict."""
        data = {
            "plans": [{
                "name": "main",
                "states": {"start": [], "end": []},
                "accepting": ["end"],
            }]
        }
        assert is_v2_format(data) is True

    def test_detect_v1_transitions_list(self):
        """v1 format has transitions as a flat list."""
        data = {
            "plans": [{
                "name": "main",
                "transitions": [{"src": "start", "dst": "end"}],
                "states": ["start", "end"],
            }]
        }
        assert is_v2_format(data) is False

    def test_detect_v2_single_plan(self):
        """Single plan object with states dict."""
        data = {
            "name": "main",
            "states": {"start": []},
            "accepting": ["start"],
        }
        assert is_v2_format(data) is True


class TestNormalizeArgs:
    """Tests for argument normalization."""

    def test_variable_reference(self):
        """Bare identifier is a variable."""
        assert _normalize_args(["user_id"]) == [{"var": "user_id"}]

    def test_string_literal(self):
        """Single-quoted string is a literal."""
        assert _normalize_args(["'hello'"]) == [{"literal": "hello"}]

    def test_integer_literal(self):
        """Number string is parsed as integer."""
        assert _normalize_args(["42"]) == [{"literal": 42}]
        assert _normalize_args(["-5"]) == [{"literal": -5}]

    def test_boolean_literal(self):
        """true/false are boolean literals."""
        assert _normalize_args(["true"]) == [{"literal": True}]
        assert _normalize_args(["false"]) == [{"literal": False}]

    def test_field_access(self):
        """Dotted identifier is a variable/expression."""
        assert _normalize_args(["user.name"]) == [{"var": "user.name"}]

    def test_expression(self):
        """Complex expression is passed as-is."""
        assert _normalize_args(["seq_len(flights)"]) == [{"var": "seq_len(flights)"}]

    def test_already_v1_format(self):
        """Already-normalized args pass through."""
        assert _normalize_args([{"var": "x"}]) == [{"var": "x"}]
        assert _normalize_args([{"literal": 42}]) == [{"literal": 42}]


class TestNormalizeUpdate:
    """Tests for update normalization."""

    def test_result_conversion(self):
        """$result is converted to $__result__."""
        assert _normalize_update({"x": "$result"}) == {"x": "$__result__"}

    def test_partial_result_conversion(self):
        """$result in expression is converted."""
        assert _normalize_update({"x": "$result.field"}) == {"x": "$__result__.field"}

    def test_no_result(self):
        """Non-result values pass through."""
        assert _normalize_update({"x": "y + 1"}) == {"x": "y + 1"}


class TestSimplePlanParsing:
    """Tests for simple plan parsing."""

    def test_minimal_plan(self):
        """Parse a minimal v2 plan."""
        json_str = '''
        {
            "plans": [{
                "name": "main",
                "inputs": {"user_id": "str"},
                "initial_values": {"user_id": "'U123'"},
                "states": {
                    "start": [{"goto": "done"}]
                },
                "accepting": ["done"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        assert "main" in plans
        plan = plans["main"]
        assert plan.name == "main"
        assert plan.input_names == ["user_id"]
        assert plan.initial_ctx == {"user_id": "'U123'"}
        assert plan.accepting == ["done"]
        assert len(plan.transitions) == 1
        assert plan.transitions[0].src == "start"
        assert plan.transitions[0].dst == "done"

    def test_plan_with_call(self):
        """Parse a plan with a tool call."""
        json_str = '''
        {
            "plans": [{
                "name": "main",
                "inputs": {"id": "str"},
                "initial_values": {"id": "'123'"},
                "vars": {"result": "Reservation"},
                "states": {
                    "lookup": [{
                        "call": "get_reservation",
                        "args": ["id"],
                        "set": {"result": "$result"},
                        "goto": "done"
                    }]
                },
                "accepting": ["done"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        plan = plans["main"]
        t = plan.transitions[0]
        assert t.action == "get_reservation"
        assert t.args == [{"var": "id"}]
        assert t.update == {"result": "$__result__"}

    def test_plan_with_guard(self):
        """Parse a plan with guarded transitions."""
        json_str = '''
        {
            "plans": [{
                "name": "main",
                "inputs": {"x": "int"},
                "initial_values": {"x": "5"},
                "states": {
                    "check": [
                        {"when": "x > 0", "goto": "positive"},
                        {"otherwise": true, "goto": "negative"}
                    ]
                },
                "accepting": ["positive"],
                "halting": ["negative"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        plan = plans["main"]
        assert len(plan.transitions) == 2
        assert plan.transitions[0].guard == "x > 0"
        assert plan.transitions[1].guard == "otherwise"


class TestInvokeParsing:
    """Tests for invoke transition parsing."""

    def test_invoke_both_branches(self):
        """Invoke with accepted and halted branches creates two transitions."""
        json_str = '''
        {
            "plans": [{
                "name": "main",
                "inputs": {"id": "str"},
                "initial_values": {"id": "'123'"},
                "states": {
                    "start": [{
                        "invoke": "sub_plan",
                        "args": ["id"],
                        "accepted": {
                            "outputs": ["result"],
                            "goto": "done"
                        },
                        "halted": {
                            "goto": "failed"
                        }
                    }]
                },
                "accepting": ["done"],
                "halting": ["failed"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        plan = plans["main"]
        assert len(plan.transitions) == 2

        accepted = [t for t in plan.transitions if t.invoke_outcome == "accepted"][0]
        assert accepted.dst == "done"
        assert accepted.invoke_output_bindings == ["result"]

        halted = [t for t in plan.transitions if t.invoke_outcome == "halted"][0]
        assert halted.dst == "failed"


class TestLLMEvalParsing:
    """Tests for llm_eval transition parsing."""

    def test_single_output(self):
        """Parse llm_eval with single output."""
        json_str = '''
        {
            "plans": [{
                "name": "main",
                "inputs": {"flights": "list[Flight]"},
                "initial_values": {},
                "states": {
                    "select": [{
                        "llm_eval": {
                            "output": "chosen",
                            "type": "Flight",
                            "from": ["flights"],
                            "hint": "Pick the best flight",
                            "ensures": "seq_contains(flights, chosen)"
                        },
                        "goto": "done"
                    }]
                },
                "accepting": ["done"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        plan = plans["main"]
        t = plan.transitions[0]
        assert t.action == "$llm_eval"
        assert t.llm_eval_def is not None
        assert len(t.llm_eval_def.outputs) == 1
        assert t.llm_eval_def.outputs[0].name == "chosen"
        assert t.llm_eval_def.hint == "Pick the best flight"
        assert t.update["chosen"] == "$__result__"


class TestForeachParsing:
    """Tests for foreach transition parsing."""

    def test_foreach(self):
        """Parse foreach transition."""
        json_str = '''
        {
            "plans": [{
                "name": "main",
                "inputs": {"flights": "list[Flight]"},
                "initial_values": {},
                "states": {
                    "process": [{
                        "when": "seq_len(flights) >= 1",
                        "foreach": {
                            "var": "f",
                            "in": "flights",
                            "call": "cancel_flight",
                            "args": ["f.id"],
                            "results": "cancel_results"
                        },
                        "goto": "done"
                    }]
                },
                "accepting": ["done"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        plan = plans["main"]
        t = plan.transitions[0]
        assert t.action == "$foreach"
        assert t.foreach_def is not None
        assert t.foreach_def.elem_var == "f"
        assert t.foreach_def.list_expr == "flights"
        assert t.foreach_def.action == "cancel_flight"
        assert t.foreach_def.result_var == "cancel_results"


class TestSubPlanParsing:
    """Tests for sub-plan parsing."""

    def test_sub_plan_with_outputs(self):
        """Parse a sub-plan with outputs and ensures."""
        json_str = '''
        {
            "plans": [{
                "name": "check_eligibility",
                "inputs": {"user_id": "str"},
                "outputs": {"eligible": "bool"},
                "requires": ["user_id != ''"],
                "ensures": ["eligible == true OR eligible == false"],
                "states": {
                    "check": [{
                        "call": "get_user",
                        "args": ["user_id"],
                        "set": {"eligible": "$result.active"},
                        "goto": "done"
                    }]
                },
                "accepting": ["done"]
            }]
        }
        '''
        plans = json_v2_to_plan_defs(json_str)
        plan = plans["check_eligibility"]
        assert plan.outputs == {"eligible": "bool"}
        assert plan.requires == ["user_id != ''"]
        assert "eligible" in plan.variables
