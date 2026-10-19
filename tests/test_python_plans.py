import pytest
from test_decision_validation import SPEC
from test_iteration_compilation import TOOL
from test_iteration_validation import BODY

from soteria.guidance.machine import PlanMachine
from soteria.guidance.tracker import FrontierTracker
from soteria.language.compilation import compile_plan
from soteria.language.parser import parse_plan
from soteria.language.plans import ChoiceMode
from soteria.language.python_expressions import PlanSyntaxError
from soteria.runtime.decisions import DecisionBinding
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome


def parse(source):
    return parse_plan(
        source,
        plan_id="authored.plan",
        tools={TOOL.id: TOOL},
        plans={BODY.id: BODY},
        decisions={SPEC.id: SPEC},
        filename="user_plan.py",
    )


def tracker(parsed, bindings):
    compiled = compile_plan(parsed.plan, {TOOL.id: TOOL}, {BODY.id: BODY})
    return FrontierTracker(
        PlanMachine(compiled.plan, {TOOL.id: TOOL}, argument_snapshots=compiled.argument_snapshots),
        bindings,
    )


def test_ordered_if_elif_preserves_priority_and_source_spans():
    parsed = parse("""def run(x: int) -> int:
    if x >= 0:
        result = 1
    elif x >= 0:
        result = 2
    else:
        result = 3
    return result
""")
    assert tracker(parsed, {"x": 0}).completion().witnesses[0].output == 1
    assert tracker(parsed, {"x": -1}).completion().witnesses[0].output == 3
    location = parsed.source_map[parsed.plan.entry]
    assert location["file"] == "user_plan.py" and location["line"] == 2


def test_explicit_choice_keeps_all_enabled_options_and_one_tool_event_consumes_one_step():
    parsed = parse("""def run() -> int:
    with choose():
        with option(True):
            value = tool("batch.read", value=7)
        with option(True):
            value = tool("batch.read", value=7)
    value = tool("batch.read", value=value)
    return value
""")
    assert any(state.mode == ChoiceMode.NONDETERMINISTIC for state in parsed.plan.states)
    run = tracker(parsed, {})
    assert len(run.state.configurations) == 2
    for index in (1, 2):
        request = CallRequest(str(index), TOOL.id, {"value": 7})
        run.commit(
            run.prepare(request), CallEvent(index, request, ToolOutcome(OutcomeStatus.SUCCESS, 7))
        )
        assert bool(run.completion().witnesses) is (index == 2)


def test_iteration_and_decisions_compile_through_the_same_registered_interfaces():
    parsed = parse("""def run(values: list[int]) -> list[int]:
    answer = decide("app.select", minimum=3)
    assert answer >= 3, "The selected value is too small"
    results = foreach("batch.identity", values, args={"value": item, "position": index}, max_items=2)
    return results
""")
    run = tracker(parsed, {"values": (7, 7)})
    assert not run.completion().witnesses
    run.record_decision(DecisionBinding("select", SPEC.id, {"minimum": 3}, 4))
    assert run.completion().witnesses[0].output == (7, 7)


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef run():\n    pass",
        "def run(x):\n    return x",
        "def run():\n    while True:\n        pass",
        "def run(x: int):\n    x = 7",
        "def run() -> int:\n    if True:\n        x = 1\n    return x",
        "def run() -> int:\n    return 1\n    x = 2",
        "def run():\n    with choose():\n        pass",
        "def run():\n    exec('bad')",
        "def run() -> int:\n    pass",
        "def run():\n    x, y = 1, 2",
        "def run(x: int = 3):\n    pass",
    ],
)
def test_unsupported_or_structurally_invalid_python_plans_are_rejected(source):
    with pytest.raises(PlanSyntaxError):
        parse(source)


def test_expression_diagnostics_locate_the_failing_source_line():
    with pytest.raises(PlanSyntaxError) as failure:
        parse("def run() -> int:\n    value = 7\n    return missing\n")
    assert failure.value.line == 3 and failure.value.column == 12
