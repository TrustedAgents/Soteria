"""Feedback a planner gets for a wrong step: what was meant and what is there instead."""

import ast

import pytest
from test_decision_validation import SPEC
from test_iteration_compilation import TOOL
from test_iteration_validation import BODY

from soteria.agent.prompting import reply_json
from soteria.language.python_actions import action
from soteria.language.python_expressions import PlanSyntaxError


def test_a_reply_in_one_code_fence_is_read_as_its_json():
    assert reply_json('```json\n{"message": "hi"}\n```') == {"message": "hi"}
    assert reply_json('```\n{"a": 1}```') == {"a": 1}
    assert reply_json(' {"a": 1} ') == {"a": 1}


def test_an_object_that_ends_the_reply_is_read_after_a_preamble():
    text = 'I need both products.\n\n{"plan_source": "x = {1}"}'
    assert reply_json(text) == {"plan_source": "x = {1}"}
    assert reply_json('Sure:\n```json\n{"a": 1}\n```') == {"a": 1}


@pytest.mark.parametrize(
    "text",
    ['{"a": 1} and more', '```json\n{"a": 1}\n``` and more ```', "", "```json\n```", "no"],
)
def test_text_after_the_json_or_no_json_is_an_invalid_reply(text):
    with pytest.raises(ValueError):
        reply_json(text)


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


def test_a_failed_precondition_is_restated_over_the_calls_own_arguments():
    from soteria import Effects, Primitive, RecordType, SequenceType, ToolContract, ToolDefinition
    from soteria.authoring import parse_expression, parse_plan
    from soteria.language.values import thaw
    from soteria.verification.reports import (
        Failure,
        Obligation,
        ObligationResult,
        ProofStatus,
        VerificationProgram,
        VerificationReport,
        failure_diagnostics,
    )

    items = RecordType((("items", SequenceType(Primitive.INT)),))
    lookup = ToolDefinition("app.lookup", RecordType((("key", Primitive.STRING),)), items)
    check = ToolDefinition(
        "app.check",
        items,
        Primitive.BOOL,
        ToolContract(parse_expression("len(args.items) >= 1", {"args": items})),
        Effects((), ()),
    )
    tools = {tool.id: tool for tool in (lookup, check)}
    plan = parse_plan(
        'def run() -> bool:\n    r = tool("app.lookup", key="k")\n'
        '    ok = tool("app.check", items=r.items)\n    return True\n',
        plan_id="app.segment",
        tools=tools,
    ).plan
    state = next(
        item.id
        for item in plan.states
        for transition in item.transitions
        if getattr(transition.action, "tool", None) == "app.check"
    )
    program = VerificationProgram(
        "ghost method VerifyPlan() {\n  assert false;\n}\n",
        (Obligation("o0", "tool_precondition", "app.check", "step", lines=(2,)),),
        (),
        {},
        source_map={
            "assertions": {"2": state},
            "states": {
                state: {
                    "plan": "app.segment",
                    "source_state": state,
                    "invocation": (),
                    "boundary": "",
                    "span": {"line": 3},
                }
            },
        },
    )
    report = VerificationReport(
        program,
        "4.10",
        (ObligationResult(program.obligations[0], ProofStatus.UNKNOWN),),
        0,
        failures=(Failure(2, "assertion might not hold", ("o0",)),),
    )
    (entry,) = thaw(failure_diagnostics(report, tools=tools, plans={plan.id: plan}))
    assert entry["requires"] == "len(args.items) >= 1"
    assert entry["at_call"] == "len(r.items) >= 1"
    assert "test it before the call" in entry["explanation"]
    # Without the plan that makes the call, the precondition is quoted as declared.
    (entry,) = thaw(failure_diagnostics(report, tools=tools))
    assert "at_call" not in entry


def _report_at(plan, tool, kind, subject, *, computed=False):
    """A report with one failed obligation located at a call to ``tool`` in ``plan``.

    The call is the one whose arguments are all constants, or with ``computed``
    the one with an argument computed in the plan.
    """
    from soteria.language.expressions import dependencies
    from soteria.verification.reports import (
        Failure,
        Obligation,
        ObligationResult,
        ProofStatus,
        VerificationProgram,
        VerificationReport,
    )

    (state,) = (
        item.id
        for item in plan.states
        for transition in item.transitions
        if getattr(transition.action, "tool", None) == tool
        and computed == any(dependencies(b.value) for b in transition.action.arguments)
    )
    program = VerificationProgram(
        "ghost method VerifyPlan() {\n  assert false;\n}\n",
        (Obligation("o0", kind, subject, "terminal", lines=(2,)),),
        (),
        {},
        source_map={
            "assertions": {"2": state},
            "states": {
                state: {
                    "plan": plan.id,
                    "source_state": state,
                    "invocation": (),
                    "boundary": "",
                    "span": {"line": 2},
                }
            },
        },
    )
    return VerificationReport(
        program,
        "4.10",
        (ObligationResult(program.obligations[0], ProofStatus.UNKNOWN),),
        0,
        failures=(Failure(2, "assertion might not hold", ("o0",)),),
    )


def test_a_rule_failing_at_a_repeated_call_names_the_recorded_event():
    from soteria import Primitive, RecordType, ToolDefinition
    from soteria.authoring import parse_plan
    from soteria.language.values import freeze, thaw
    from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
    from soteria.verification.reports import failure_diagnostics

    lookup = ToolDefinition(
        "app.lookup", RecordType((("key", Primitive.STRING),)), Primitive.STRING
    )
    tools = {lookup.id: lookup}

    def segment(body):
        return parse_plan(
            f"def run() -> bool:\n{body}    return True\n", plan_id="app.segment", tools=tools
        ).plan

    def recorded(key, status=OutcomeStatus.SUCCESS):
        request = CallRequest("c1", "app.lookup", freeze({"key": key}))
        return (CallEvent(1, request, ToolOutcome(status, "user_1")),)

    def entry(plan, history, computed=False):
        report = _report_at(plan, "app.lookup", "policy", "app.one_user", computed=computed)
        (only,) = thaw(failure_diagnostics(report, plans={plan.id: plan}, history=history))
        return only

    again = segment('    u = tool("app.lookup", key="k")\n')
    repeated = entry(again, recorded("k"))
    assert repeated["repeats_event"] == 1
    assert "repeats event 1" in repeated["explanation"]
    assert "instead of making the call again" in repeated["explanation"]
    # Other arguments, a recorded call that failed, or no history: the failure is
    # reported as before.
    other = segment('    u = tool("app.lookup", key="j")\n')
    for plan, history in (
        (other, recorded("k")),
        (again, recorded("k", OutcomeStatus.FAILED)),
        (again, ()),
    ):
        assert "repeats_event" not in entry(plan, history)
    # An argument computed in the plan is not compared, even if it may be equal.
    chained = segment('    a = tool("app.lookup", key="k")\n    u = tool("app.lookup", key=a)\n')
    assert "repeats_event" not in entry(chained, recorded("k"), computed=True)
