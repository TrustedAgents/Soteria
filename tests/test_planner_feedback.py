"""Feedback a planner gets for a wrong step: what was meant and what is there instead."""

import ast

import pytest
from test_decision_validation import SPEC
from test_iteration_compilation import TOOL
from test_iteration_validation import BODY

from soteria.language.python_actions import action
from soteria.language.python_expressions import PlanSyntaxError


def parse(source):
    return action(
        ast.parse(source, mode="eval").body,
        tools={TOOL.id: TOOL},
        plans={BODY.id: BODY},
        decisions={SPEC.id: SPEC},
    )


def test_an_identifier_used_in_the_wrong_form_is_named_with_its_right_form():
    with pytest.raises(PlanSyntaxError, match=r"it is a tool: call it with tool\("):
        parse(f"invoke('{TOOL.id}', value=7)")
    with pytest.raises(PlanSyntaxError, match=r"it is a reusable plan: use invoke\("):
        parse(f"tool('{BODY.id}', value=7, position=0)")
    with pytest.raises(PlanSyntaxError, match=r"it is a decision: use decide\("):
        parse(f"tool('{SPEC.id}', minimum=3)")
    with pytest.raises(PlanSyntaxError, match=r"Unknown tool definition: app\.none$"):
        parse("tool('app.none')")
