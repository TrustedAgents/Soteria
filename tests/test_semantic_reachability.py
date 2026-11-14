from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_dafny_plans import TASK
from test_dafny_plans import runner as runner

from soteria import Effects, ToolContract, ToolDefinition, load_configuration
from soteria.language.expressions import Operation, Operator, Variable, literal
from soteria.language.plans import (
    Call,
    ChoiceMode,
    Decide,
    DecisionSpec,
    Invoke,
    PlanContract,
    PlanDefinition,
    State,
    Terminal,
    Transition,
)
from soteria.language.types import Primitive, RecordType
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.reachability import ReachabilityStatus, analyze_reachability
from soteria.verification.reports import ObligationResult, ProofStatus, VerificationReport


def config(*, tools=(), plans=()):
    return load_configuration(
        tools=[SimpleNamespace(namespace="reach.tools", version="1", tools=tools, types=())],
        plans=[SimpleNamespace(namespace="reach.plans", version="1", plans=plans, types=())],
        task_types=[TASK],
    )


def branching(guard=literal(False), *, mode=ChoiceMode.ORDERED, parameters=RecordType()):
    return PlanDefinition(
        "reach.branch",
        "entry",
        (
            State(
                "entry",
                (Transition("chosen", "branch", guard), Transition("otherwise", "done")),
                mode,
            ),
            State("branch", (Transition("finish", "done"),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        parameters=parameters,
    )


def by_state(report):
    return {s.state: s for s in report.states}


def test_literal_false_state_requires_a_proof_of_absence(runner):
    snapshot, plan = config(), branching()
    assert runner.verify(generate_plan(snapshot, plan, TASK.id, {})).proved
    report = analyze_reachability(snapshot, plan, TASK.id, {}, runner=runner)
    assert not report.proved
    assert by_state(report)["entry"].status == ReachabilityStatus.REACHABLE
    dead = by_state(report)["branch"]
    assert dead.status == ReachabilityStatus.UNREACHABLE
    assert not dead.existence.proved and dead.absence.proved
    assert dead.source["source_state"] == "branch"


def test_parameterized_scope_distinguishes_session_pruning_from_dead_library_code(runner):
    plan = branching(Variable("choice"), parameters=RecordType((("choice", Primitive.BOOL),)))
    concrete = analyze_reachability(config(), plan, TASK.id, {"choice": False}, runner=runner)
    parameterized = analyze_reachability(
        config(), plan, TASK.id, {}, scope="parameterized_inputs", runner=runner
    )
    assert by_state(concrete)["branch"].status == ReachabilityStatus.UNREACHABLE
    assert parameterized.proved
    assert parameterized.premises != concrete.premises
    assert parameterized.scope == "parameterized_inputs"


@pytest.mark.parametrize(
    "mode,expected",
    [
        (ChoiceMode.ORDERED, ReachabilityStatus.UNREACHABLE),
        (ChoiceMode.NONDETERMINISTIC, ReachabilityStatus.REACHABLE),
    ],
)
def test_ordered_exclusions_and_nondeterministic_alternatives(mode, expected, runner):
    plan = branching(literal(True), mode=mode)
    entry = replace(
        plan.states[0], transitions=(Transition("first", "done"), Transition("second", "branch"))
    )
    plan = replace(plan, states=(entry, *plan.states[1:]))
    assert (
        by_state(analyze_reachability(config(), plan, TASK.id, {}, runner=runner))["branch"].status
        == expected
    )


@pytest.mark.parametrize("where", ["entry", "tool", "decision"])
def test_inconsistent_assumptions_are_not_hidden_by_vacuous_safety(where, runner):
    tool = ToolDefinition(
        "reach.impossible", RecordType(), Primitive.INT, ToolContract(ensures=literal(False))
    )
    decision = DecisionSpec(
        "reach.decision", RecordType(), Primitive.INT, PlanContract(ensures=literal(False))
    )
    action = Decide(decision) if where == "decision" else Call(tool.id)
    plan = PlanDefinition(
        "reach.assumptions",
        "entry",
        (
            State("entry", (Transition("act", "after", action=action),)),
            State("after", (Transition("finish", "done"),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        contract=PlanContract(requires=literal(where != "entry")),
    )
    report = analyze_reachability(config(tools=(tool,)), plan, TASK.id, {}, runner=runner)
    assert by_state(report)["after"].status == ReachabilityStatus.UNREACHABLE
    if where == "entry":
        assert by_state(report)["entry"].status == ReachabilityStatus.UNREACHABLE


def test_freshness_blocks_a_path_and_rereading_restores_it(runner):
    read = ToolDefinition("reach.read", RecordType(), Primitive.INT, effects=Effects(("r",), ()))
    write = ToolDefinition("reach.write", RecordType(), Primitive.UNIT, effects=Effects((), ("r",)))
    for refresh in (False, True):
        states = [
            State("entry", (Transition("read", "write", action=Call(read.id, bind="x")),)),
            State(
                "write",
                (
                    Transition(
                        "write_call", "refresh" if refresh else "guard", action=Call(write.id)
                    ),
                ),
            ),
            State(
                "guard",
                (
                    Transition(
                        "positive", "after", Operation(Operator.GT, (Variable("x"), literal(0)))
                    ),
                    Transition("otherwise", "done"),
                ),
            ),
            State("after", (Transition("finish", "done"),)),
            State("done", terminal=Terminal.ACCEPT),
        ]
        if refresh:
            states.append(
                State("refresh", (Transition("reread", "guard", action=Call(read.id, bind="x")),))
            )
        plan = PlanDefinition(
            "reach.fresh", "entry", tuple(states), variables=RecordType((("x", Primitive.INT),))
        )
        report = analyze_reachability(config(tools=(read, write)), plan, TASK.id, {}, runner=runner)
        assert by_state(report)["after"].status == (
            ReachabilityStatus.REACHABLE if refresh else ReachabilityStatus.UNREACHABLE
        )


def test_existential_inhabitation_does_not_replace_universal_nonblocking(runner):
    plan = branching(Variable("choice"), parameters=RecordType((("choice", Primitive.BOOL),)))
    entry = replace(plan.states[0], transitions=(plan.states[0].transitions[0],))
    plan = replace(plan, states=(entry, *plan.states[1:]))
    assert analyze_reachability(
        config(), plan, TASK.id, {}, scope="parameterized_inputs", runner=runner
    ).proved
    assert not runner.verify(generate_plan(config(), plan, TASK.id, {"choice": False})).proved


def test_nested_subplan_source_locations_and_synthetic_boundaries(runner):
    child = branching()
    parent = PlanDefinition(
        "reach.parent",
        "entry",
        (
            State("entry", (Transition("invoke", "done", action=Invoke(child.id)),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
    )
    report = analyze_reachability(config(plans=(child,)), parent, TASK.id, {}, runner=runner)
    dead = next(
        s
        for s in report.states
        if s.source["plan"] == child.id and s.source["source_state"] == "branch"
    )
    assert dead.required and dead.status == ReachabilityStatus.UNREACHABLE
    assert dead.source["invocation"]
    assert all(not s.required for s in report.states if s.source["boundary"])


class UnknownRunner:
    def verify(self, program):
        return VerificationReport(
            program,
            "test",
            tuple(
                ObligationResult(o, ProofStatus.UNKNOWN, "No proof") for o in program.obligations
            ),
            0,
        )


def test_unknown_is_not_unreachable_and_limits_report_unsupported():
    report = analyze_reachability(config(), branching(), TASK.id, {}, runner=UnknownRunner())
    assert all(s.status == ReachabilityStatus.UNKNOWN for s in report.states)
    assert not report.proved
    report = analyze_reachability(
        config(), branching(), TASK.id, {}, runner=UnknownRunner(), expansion_limit=1
    )
    assert all(s.status == ReachabilityStatus.UNSUPPORTED for s in report.states)
    assert not report.proved


def test_reports_for_another_program_are_rejected():
    class WrongRunner(UnknownRunner):
        def verify(self, program):
            return super().verify(replace(program, source=program.source + "\n// foreign\n"))

    with pytest.raises(ValueError, match="different program"):
        analyze_reachability(config(), branching(), TASK.id, {}, runner=WrongRunner())


def test_entry_assumptions_are_checked_even_when_entry_is_terminal(runner):
    plan = PlanDefinition(
        "reach.empty",
        "done",
        (State("done", terminal=Terminal.ACCEPT),),
        contract=PlanContract(requires=literal(False)),
    )
    report = analyze_reachability(config(), plan, TASK.id, {}, runner=runner)
    assert len(report.states) == 1 and report.states[0].required
    assert report.states[0].status == ReachabilityStatus.UNREACHABLE


def test_registered_child_with_candidate_root_id_keeps_its_own_required_states():
    child = replace(branching(), id="reach.same")
    candidate = PlanDefinition(
        "reach.same",
        "invoke",
        (
            State("invoke", (Transition("call_child", "finish", action=Invoke(child.id)),)),
            State("finish", terminal=Terminal.ACCEPT),
        ),
    )
    report = analyze_reachability(
        config(plans=(child,)), candidate, TASK.id, {}, runner=UnknownRunner()
    )
    dead = next(s for s in report.states if s.source["source_state"] == "branch")
    assert dead.source["invocation"] and dead.required


def test_source_spans_are_retained_for_user_authored_states():
    from soteria.authoring import parse_plan

    plan = parse_plan(
        "def run(x: bool) -> bool:\n    if x:\n        return True\n    return False\n",
        plan_id="reach.locations",
    ).plan
    report = analyze_reachability(config(), plan, TASK.id, {"x": True}, runner=UnknownRunner())
    assert report.states[0].source["span"]["line"] == 2


@pytest.mark.parametrize("mode", tuple(ChoiceMode))
def test_sibling_guard_errors_follow_runtime_choice_evaluation(mode, runner):
    from soteria.guidance.machine import PlanMachine, TrackingError
    from soteria.language.types import SequenceType

    invalid = Operation(Operator.AT, (literal((), SequenceType(Primitive.BOOL)), literal(0)))
    plan = branching(literal(True), mode=mode)
    entry = replace(
        plan.states[0],
        transitions=(
            Transition("chosen", "branch"),
            Transition("invalid", "done", invalid),
        ),
    )
    plan = replace(plan, states=(entry, *plan.states[1:]))
    machine = PlanMachine(plan, {})
    if mode == ChoiceMode.NONDETERMINISTIC:
        with pytest.raises(TrackingError, match="bounds"):
            machine.start({})
    else:
        assert machine.start({})
    state = by_state(analyze_reachability(config(), plan, TASK.id, {}, runner=runner))["branch"]
    assert state.status == (
        ReachabilityStatus.UNREACHABLE
        if mode == ChoiceMode.NONDETERMINISTIC
        else ReachabilityStatus.REACHABLE
    )


def test_unknown_nondeterministic_sibling_does_not_block_enabled_path(runner):
    read = ToolDefinition(
        "reach.read_bool", RecordType(), Primitive.BOOL, effects=Effects(("r",), ())
    )
    write = ToolDefinition(
        "reach.write_bool", RecordType(), Primitive.UNIT, effects=Effects((), ("r",))
    )
    plan = PlanDefinition(
        "reach.unknown_sibling",
        "entry",
        (
            State("entry", (Transition("read", "write", action=Call(read.id, bind="x")),)),
            State("write", (Transition("write", "route", action=Call(write.id)),)),
            State(
                "route",
                (Transition("enabled", "after"), Transition("unknown", "done", Variable("x"))),
                ChoiceMode.NONDETERMINISTIC,
            ),
            State("after", (Transition("finish", "done"),)),
            State("done", terminal=Terminal.ACCEPT),
        ),
        variables=RecordType((("x", Primitive.BOOL),)),
    )
    report = analyze_reachability(config(tools=(read, write)), plan, TASK.id, {}, runner=runner)
    assert by_state(report)["after"].status == ReachabilityStatus.REACHABLE


def test_iteration_occurrences_have_distinct_feasible_source_paths(runner):
    from test_iteration_compilation import CALL_BODY, TOOL
    from test_iteration_validation import batch

    report = analyze_reachability(
        config(tools=(TOOL,), plans=(CALL_BODY,)),
        batch(max_items=2),
        TASK.id,
        {"values": (7, 7)},
        runner=runner,
    )
    children = [s for s in report.states if s.required and s.source["plan"] == CALL_BODY.id]
    assert len(children) == 2
    assert {s.source["invocation"] for s in children} == {
        ("iterate", "occurrence_0"),
        ("iterate", "occurrence_1"),
    }
    assert all(s.status == ReachabilityStatus.REACHABLE for s in children)
    assert report.proved
