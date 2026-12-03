"""Sub-plan contracts over the tool-call trace (design D20), checked with real Dafny.

A certified sub-plan's calls enter its caller's trace as rows the caller knows only
through the certificate's clauses. Each case pins a verdict that hiding those calls,
or assuming a proved rule over the trace after the call, gets wrong.
"""

from dataclasses import replace
from random import Random
from types import SimpleNamespace

import pytest
from test_verified_admission import StubRunner

from soteria import (
    CheckPhase,
    ConfigurationError,
    Effects,
    Policy,
    Primitive,
    RecordType,
    Soteria,
    Specification,
    TaskType,
    ToolContract,
    ToolDefinition,
    effect_schema,
    trace_schema,
)
from soteria.authoring import parse_expression, parse_plan
from soteria.language.closure import conjuncts, settled_by_certificate, shift_invariant
from soteria.language.compilation import compile_plan
from soteria.language.expressions import Quantifier, QuantifierKind, evaluate_rows
from soteria.language.validation import PlanValidationError, validate_plan
from soteria.language.values import freeze
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.summaries import exit_frames

EMPTY = RecordType(())
KEY = RecordType((("key", Primitive.INT),))
TRUE_RESULT = ToolContract(ensures=parse_expression("result", {"result": Primitive.BOOL}))
CHECK = ToolDefinition("app.check", EMPTY, Primitive.BOOL, effects=Effects(("status",), ()))
NOTIFY = ToolDefinition("app.notify", EMPTY, Primitive.BOOL, TRUE_RESULT, Effects((), ("outbox",)))
CANCEL = ToolDefinition("app.cancel", EMPTY, Primitive.BOOL, effects=Effects((), ("booking",)))
ASK = ToolDefinition("app.ask", KEY, Primitive.BOOL, effects=Effects((), ("thread",)))
ANSWER = ToolDefinition("app.answer", KEY, Primitive.BOOL, effects=Effects((), ("thread",)))
TOOLS = {tool.id: tool for tool in (CHECK, NOTIFY, CANCEL, ASK, ANSWER)}
SCHEMA = trace_schema(TOOLS, EMPTY)

CHECKED = (
    'all(any(c.index < n.index and c.result for c in results["app.check"]) '
    'for n in attempts["app.notify"])'
)
SENT = 'any(n.result for n in results["app.notify"])'
QUIET = (
    'all(all(c.index > n.index for c in attempts["app.cancel"]) for n in attempts["app.notify"])'
)
ANSWERED = (
    'all(any(y.index > x.index and y.args.key == x.args.key for y in attempts["app.answer"]) '
    'for x in attempts["app.ask"])'
)
EARLY = 'all(n.index <= 2 for n in attempts["app.notify"])'
FINISH = (CheckPhase.FINISH,)


def rule(name, formula, phases=None):
    spec = Specification(
        f"app.{name}.spec",
        parse_expression(formula, SCHEMA),
        **({} if phases is None else {"phases": phases}),
    )
    return Policy(f"app.{name}", f"Rule {name}", (spec,), ("app.task",))


def plan(name, body, library=(), effect=None):
    parsed = parse_plan(
        body, plan_id=f"app.{name}", tools=TOOLS, plans={item.id: item for item in library}
    ).plan
    if effect is None:
        return parsed
    clause = parse_expression(effect, effect_schema(TOOLS, parsed.parameters, parsed.result))
    return replace(parsed, contract=replace(parsed.contract, effect=clause))


def component(namespace, **definitions):
    return SimpleNamespace(namespace=namespace, version="1", types=(), **definitions)


def engine(rules, library, runner, **options):
    return Soteria(
        tools=(component("app.tools", tools=tuple(TOOLS.values())),),
        plans=(component("app.plans", plans=library),),
        policies=(component("app.rules", policies=rules),),
        task_types=(TaskType("app.task", required_policy_sets=("app.rules",)),),
        dafny=runner,
        **options,
    )


def verify(rules, library, parent, runner, **options):
    return engine(rules, library, runner, **options).start_session("app.task", {}).verify(
        parent, {}
    ).report


def summaries(report):
    return {item["plan"]: item for item in report.program.source_map.get("summaries", ())}


def blamed(report):
    """Policies the verifier reported as not proved, by specification ID."""
    obligations = {item.id: item for item in report.program.obligations}
    return {
        obligations[identifier].subject
        for failure in report.failures
        for identifier in failure.obligations
        if obligations[identifier].kind == "policy"
    }


@pytest.fixture(scope="module")
def runner():
    backend = DafnyRunner(timeout_seconds=60)
    if not backend.executable:
        pytest.skip("Requires real Dafny")
    return backend


SEND = plan(
    "send",
    "def send() -> bool:\n"
    '    ok = tool("app.check")\n'
    "    if ok:\n"
    '        sent = tool("app.notify")\n'
    "        return sent\n"
    "    halt()\n",
)
ALERT = plan("alert", 'def alert() -> bool:\n    sent = tool("app.notify")\n    return sent\n')
INVOKE_SEND = "def main() -> bool:\n    done = invoke('app.send')\n    return done\n"
CANCEL_THEN_ALERT = (
    "def main() -> bool:\n"
    '    gone = tool("app.cancel")\n'
    '    done = invoke("app.alert")\n'
    "    return done\n"
)


def test_cx2_a_goal_met_inside_the_sub_plan_proves_the_parent(runner):
    rules = (rule("checked", CHECKED), rule("sent", SENT, FINISH))
    parent = plan("parent", INVOKE_SEND, (SEND,))
    report = verify(rules, (SEND,), parent, runner)
    assert report.proved, report.diagnostics
    # The goal is not prefix-closed: it was tried at the sub-plan's accepting exits,
    # proved there, and reaches the parent as a clause over the added rows.
    assert summaries(report)["app.send"]["finish_policies_proved"] == ("app.sent.spec",)
    assert "Grows(" in report.program.source and "AppendRows(" in report.program.source
    inlined = verify(rules, (SEND,), parent, runner, modular_verification=False)
    assert inlined.proved == report.proved
    # Hiding the sub-plan's calls rejected this parent.
    assert not verify(rules, (SEND,), parent, runner, trace_contracts=False).proved


def test_cx4_a_notify_after_the_parents_cancel_is_rejected(runner):
    rules = (rule("quiet", QUIET),)
    parent = plan("parent", CANCEL_THEN_ALERT, (ALERT,))
    report = verify(rules, (ALERT,), parent, runner)
    assert not report.proved
    assert "app.alert" in summaries(report)  # Rejected through the certificate, not inlined.
    assert blamed(report) == {"app.quiet.spec"}
    inlined = verify(rules, (ALERT,), parent, runner, modular_verification=False)
    assert inlined.proved == report.proved
    assert blamed(inlined) == {"app.quiet.spec"}
    # Hiding the sub-plan's calls proved this parent, which always breaks the rule.
    assert verify(rules, (ALERT,), parent, runner, trace_contracts=False).proved
    # Without the cancellation the same invocation conforms.
    alone = plan(
        "alone", 'def main() -> bool:\n    done = invoke("app.alert")\n    return done\n', (ALERT,)
    )
    assert verify(rules, (ALERT,), alone, runner).proved


def test_a_rule_proved_for_the_sub_plans_rows_does_not_answer_the_parents(runner):
    # Every question has a later answer with the same key. The sub-plan asks and
    # answers its own question, so the rule holds over its rows and is a clause of
    # its certificate. The parent's question has another key and stays open.
    rules = (rule("answered", ANSWERED, FINISH),)
    exchange = plan(
        "exchange",
        "def exchange() -> bool:\n"
        '    asked = tool("app.ask", key=2)\n'
        '    answered = tool("app.answer", key=2)\n'
        "    return True\n",
    )
    body = (
        "def main() -> bool:\n"
        '    asked = tool("app.ask", key=1)\n'
        '    done = invoke("app.exchange")\n'
    )
    open_question = plan("parent", body + "    return done\n", (exchange,))
    report = verify(rules, (exchange,), open_question, runner)
    assert summaries(report)["app.exchange"]["finish_policies_proved"] == ("app.answered.spec",)
    assert not report.proved
    assert blamed(report) == {"app.answered.spec"}
    assert not verify(rules, (exchange,), open_question, runner, modular_verification=False).proved
    # The clause is still used: a parent that answers its own question proves.
    closed = plan(
        "closed", body + '    replied = tool("app.answer", key=1)\n    return done\n', (exchange,)
    )
    report = verify(rules, (exchange,), closed, runner)
    assert report.proved, report.diagnostics


def test_a_rule_over_absolute_indices_is_not_carried_into_the_parent(runner):
    # Alone the sub-plan notifies at index 1. After two calls of the parent its
    # notification has index 3. Assumed over the added rows, the rule would say
    # that there are none, and the parent would prove.
    rules = (rule("early", EARLY),)
    parent = plan(
        "parent",
        "def main() -> bool:\n"
        '    first = tool("app.check")\n'
        '    second = tool("app.check")\n'
        '    done = invoke("app.alert")\n'
        "    return done\n",
        (ALERT,),
    )
    assert not shift_invariant(rules[0].specifications[0].formula)
    report = verify(rules, (ALERT,), parent, runner)
    assert "app.alert" in summaries(report)
    assert not report.proved
    assert blamed(report) == {"app.early.spec"}
    assert not verify(rules, (ALERT,), parent, runner, modular_verification=False).proved


VERIFY_BODY = 'def verify() -> bool:\n    ok = tool("app.check")\n    return ok\n'
VERIFIED = 'not result or any(c.result for c in added.results["app.check"])'
NOTIFY_IF_VERIFIED = (
    "def main() -> bool:\n"
    '    ok = invoke("app.verify")\n'
    "    if ok:\n"
    '        sent = tool("app.notify")\n'
    "    return ok\n"
)


def test_a_parent_can_rely_on_a_declared_effect_clause(runner):
    rules = (rule("checked", CHECKED),)
    declared = plan("verify", VERIFY_BODY, effect=VERIFIED)
    parent = plan("parent", NOTIFY_IF_VERIFIED, (declared,))
    report = verify(rules, (declared,), parent, runner)
    assert report.proved, report.diagnostics
    assert summaries(report)["app.verify"]["effect_clause"]
    assert verify(rules, (declared,), parent, runner, modular_verification=False).proved
    # The return contract alone does not say that a check succeeded.
    silent = plan("verify", VERIFY_BODY)
    report = verify(rules, (silent,), plan("parent", NOTIFY_IF_VERIFIED, (silent,)), runner)
    assert "app.verify" in summaries(report)
    assert not report.proved
    assert blamed(report) == {"app.checked.spec"}


def test_an_effect_clause_the_body_does_not_meet_is_not_certified(runner):
    wrong = plan("verify", VERIFY_BODY, effect='any(c.result for c in added.results["app.check"])')
    system = engine((rule("checked", CHECKED),), (wrong,), runner)
    assert system.prepare("app.task", {}) == {"app.verify": False}


def test_a_certificate_without_the_goal_does_not_admit_the_plan_on_its_own(runner):
    # The probe never notifies. It is certified, since a sub-plan need not meet the
    # goal itself, but proposed as a whole plan it must.
    rules = (rule("checked", CHECKED), rule("sent", SENT, FINISH))
    probe = PROBE
    system = engine(rules, (probe,), runner)
    assert system.prepare("app.task", {}) == {"app.probe": True}
    report = system.start_session("app.task", {}).verify(probe, {}).report
    assert not report.proved
    assert "admission" not in report.program.source_map
    # A parent that sends the notification after the probe meets the goal.
    parent = plan(
        "parent",
        "def main() -> bool:\n"
        '    ok = invoke("app.probe")\n'
        "    if ok:\n"
        '        sent = tool("app.notify")\n'
        "        return sent\n"
        "    halt()\n",
        (probe,),
    )
    report = system.start_session("app.task", {}).verify(parent, {}).report
    assert summaries(report)["app.probe"]["finish_policies_not_proved"] == ("app.sent.spec",)
    # The probe's certificate has no clause about a successful check.
    assert not report.proved and blamed(report) == {"app.checked.spec"}


PROBE = plan("probe", 'def probe() -> bool:\n    ok = tool("app.check")\n    return ok\n')
CHECK_THEN_NOTIFY = '    ok = tool("app.check")\n    if ok:\n        sent = tool("app.notify")\n'


@pytest.mark.parametrize(
    "body, proved, inlined",
    [
        # The parent's own rows before the call are checked at the call.
        (CHECK_THEN_NOTIFY + '    done = invoke("app.send")\n    return True\n', True, True),
        (
            '    sent = tool("app.notify")\n    done = invoke("app.send")\n    return True\n',
            False,
            False,
        ),
        # Its rows after the call are checked one by one against the grown logs.
        ('    done = invoke("app.send")\n' + CHECK_THEN_NOTIFY + "    return True\n", True, True),
        # The parent knows the sub-plan's rows only through the certificate's
        # clauses, and none says that its check succeeded. The inlined body does.
        (
            '    done = invoke("app.send")\n    sent = tool("app.notify")\n    return True\n',
            False,
            True,
        ),
        # A check made before the call still supports a notification after it.
        (
            '    ok = tool("app.check")\n    seen = invoke("app.probe")\n'
            '    if ok:\n        sent = tool("app.notify")\n    return True\n',
            True,
            True,
        ),
        (
            '    first = invoke("app.send")\n    second = invoke("app.send")\n    return True\n',
            True,
            True,
        ),
    ],
)
def test_the_certificate_settles_the_sub_plans_rows_among_the_parents(
    runner, body, proved, inlined
):
    # "Every notify has an earlier successful check" is decided for the sub-plan's
    # notifications by its certificate, wherever they stand in the parent's trace.
    rules = (rule("checked", CHECKED),)
    library = (SEND, PROBE)
    parent = plan("parent", "def main() -> bool:\n" + body, library)
    report = verify(rules, library, parent, runner)
    assert summaries(report)
    assert report.proved is proved, report.diagnostics
    if not proved:
        assert blamed(report) == {"app.checked.spec"}
    assert verify(rules, library, parent, runner, modular_verification=False).proved is inlined


def test_rows_are_settled_on_one_branch_and_checked_after_the_join(runner):
    rules = (rule("checked", CHECKED),)
    body = (
        "def main() -> bool:\n"
        '    first = tool("app.check")\n'
        "    if first:\n"
        '        done = invoke("app.send")\n'
        '    again = tool("app.check")\n'
        "    if again:\n"
        '        sent = tool("app.notify")\n'
        "    return True\n"
    )
    report = verify(rules, (SEND,), plan("parent", body, (SEND,)), runner)
    assert report.proved, report.diagnostics
    # Notifying when the second check fails is unchecked where the first failed too.
    unchecked = body.replace("    if again:\n", "    if not again:\n")
    report = verify(rules, (SEND,), plan("parent", unchecked, (SEND,)), runner)
    assert not report.proved and blamed(report) == {"app.checked.spec"}


FRESH = (
    'all(any(c.index < n.index and c.result and all(w.index <= c.index or w.index >= n.index '
    'for w in attempts["app.cancel"]) for c in results["app.check"]) '
    'for n in attempts["app.notify"])'
)


@pytest.mark.parametrize(
    "formula, settled",
    [
        (CHECKED, True),
        # A check with no cancellation between it and the notification: an earlier
        # cancellation of the caller comes before the sub-plan's check.
        (FRESH, True),
        # An earlier cancellation of the caller breaks it for the sub-plan's notify.
        (QUIET, False),
        # The answer comes later, so the rule is not decided when the row appears.
        (ANSWERED, False),
        (SENT, False),
        # The caller's earlier requests count as well.
        (
            'all(all(w.args.key == n.args.key for w in attempts["app.ask"]) '
            'for n in attempts["app.answer"])',
            False,
        ),
    ],
)
def test_which_rules_a_certificate_settles_for_the_sub_plans_rows(formula, settled):
    parsed = parse_expression(formula, SCHEMA)
    assert bool(settled_by_certificate(parsed)) is settled


def random_trace(random):
    """Calls with indices 1..n, split into a caller's rows, a sub-plan's, and later ones."""
    calls = [
        (index, random.choice(sorted(TOOLS)), random.choice((1, 2)), random.random() < 0.6)
        for index in range(1, random.randint(2, 9))
    ]
    first, last = sorted(random.choices(range(len(calls) + 1), k=2))

    def view(rows):
        logs = {"attempts": {tool: [] for tool in TOOLS}, "results": {tool: [] for tool in TOOLS}}
        for index, tool, key, result in rows:
            args = {"key": key} if TOOLS[tool].parameters == KEY else {}
            logs["attempts"][tool].append({"args": args, "index": index})
            logs["results"][tool].append({"args": args, "index": index, "result": result})
        return freeze({**logs, "task": {}})

    return view(calls[first:last]), view(calls[:last]), view(calls)


@pytest.mark.parametrize("formula, settled", [(CHECKED, True), (FRESH, True), (QUIET, False)])
def test_a_settled_instance_holds_wherever_the_sub_plans_rows_stand(formula, settled):
    # The claim behind settling, checked on concrete traces with the evaluator: an
    # instance that holds over the sub-plan's rows alone still holds with a
    # caller's rows in front and with later rows behind. The rule that is not
    # settled shows that the traces can break an instance.
    random = Random(20261118)
    nodes = [
        node
        for node in conjuncts(parse_expression(formula, SCHEMA))
        if isinstance(node, Quantifier) and node.kind == QuantifierKind.ALL
    ]
    assert bool(settled_by_certificate(parse_expression(formula, SCHEMA))) is settled
    broken = 0
    for _ in range(400):
        alone, with_earlier, complete = random_trace(random)
        for node in nodes:
            rows = alone[node.source.record.name][node.source.name]
            before = evaluate_rows(node, rows, alone, SCHEMA)
            for later in (with_earlier, complete):
                after = evaluate_rows(node, rows, later, SCHEMA)
                broken += any(
                    a.is_true and not b.is_true for a, b in zip(before, after, strict=True)
                )
    assert (broken == 0) is settled


def test_the_airline_rules_a_certificate_settles():
    from benchmarks.tau2_airline.policies import POLICIES

    unsettled = {
        spec.id
        for policy in POLICIES
        for spec in policy.specifications
        if len(settled_by_certificate(spec.formula)) != len(conjuncts(spec.formula))
        or not shift_invariant(spec.formula)
    }
    # A transfer needs a flown check for every earlier reservation lookup, the
    # caller's included, so a certificate cannot decide it for the sub-plan's row.
    assert unsettled == {
        "tau2.transfer_after_reservation_requires_flown_check.spec",
        "tau2.transfer_requires_reservation_context.spec",
    }


def test_exit_frames_follow_the_calls_on_the_way_to_each_exit():
    accept, halt, failure = exit_frames(compile_plan(SEND, TOOLS).plan)
    check = {("attempts", "app.check"), ("results", "app.check")}
    assert accept == check | {("attempts", "app.notify"), ("results", "app.notify")}
    assert halt == check
    # A failed notify leaves its attempt, and no result.
    assert failure == check | {("attempts", "app.notify")}
    silent = plan("silent", "def silent() -> bool:\n    return True\n")
    assert exit_frames(compile_plan(silent, TOOLS).plan) == (frozenset(), None, None)


@pytest.mark.parametrize(
    "effect",
    [
        'all(c.index <= 1 for c in added.results["app.check"])',  # An absolute index.
        "len(added.results) == 0",  # Not a per-tool log.
        'any(c.result for c in results["app.check"])',  # The whole trace is not readable.
        'len(added.results["app.check"])',  # Not a condition.
    ],
)
def test_effect_clauses_are_validated(effect):
    parsed = plan("verify", VERIFY_BODY)
    with pytest.raises((PlanValidationError, TypeError, ValueError)):
        clause = parse_expression(effect, effect_schema(TOOLS, parsed.parameters, parsed.result))
        validate_plan(replace(parsed, contract=replace(parsed.contract, effect=clause)), TOOLS)
    declared = plan("verify", VERIFY_BODY, effect=VERIFIED)
    validate_plan(declared, TOOLS)
    with pytest.raises(ConfigurationError):
        engine((), (replace(declared, id="app.other"), declared), StubRunner())


def test_a_rule_checked_at_call_boundaries_keeps_inlining():
    # A readback rule is not prefix-closed. Declared for call boundaries, it must
    # hold inside the sub-plan as well, over rows of both plans.
    readback = (
        'all(any(c.index > n.index for c in results["app.check"]) '
        'for n in attempts["app.notify"])'
    )
    parent = plan("parent", INVOKE_SEND, (SEND,))
    report = verify((rule("readback", readback),), (SEND,), parent, StubRunner())
    assert "summaries" not in report.program.source_map
    finish_only = verify((rule("readback", readback, FINISH),), (SEND,), parent, StubRunner())
    assert "app.send" in summaries(finish_only)


def test_plans_without_a_certified_invoke_are_encoded_as_before():
    rules = (rule("checked", CHECKED), rule("sent", SENT, FINISH))
    direct = plan(
        "direct",
        "def main() -> bool:\n"
        '    ok = tool("app.check")\n'
        "    if ok:\n"
        '        sent = tool("app.notify")\n'
        "        return sent\n"
        "    halt()\n",
    )
    sources = {
        verify(rules, (SEND,), direct, StubRunner(), **options).program.source
        for options in ({}, {"trace_contracts": False}, {"modular_verification": False})
    }
    assert len(sources) == 1
    (source,) = sources
    assert "Grows" not in source and "AppendRows" not in source and "predicate" not in source
