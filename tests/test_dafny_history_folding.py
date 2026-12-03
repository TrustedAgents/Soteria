"""Folding recorded history into constants must not change what is proved."""

import os
from types import SimpleNamespace

import pytest
from test_dafny_expressions import _verify

from soteria import (
    Effects,
    Policy,
    Specification,
    TaskType,
    ToolDefinition,
    load_configuration,
    trace_schema,
)
from soteria.authoring import parse_expression, parse_plan
from soteria.language.expressions import (
    Field,
    Literal,
    Quantifier,
    evaluate,
    literal,
)
from soteria.language.expressions import Operation as Op
from soteria.language.expressions import Operator as O
from soteria.language.expressions import QuantifierKind as Q
from soteria.language.expressions import Variable as V
from soteria.language.types import Primitive as P
from soteria.language.types import RecordType, SequenceType
from soteria.language.values import freeze
from soteria.runtime.events import CallEvent, CallRequest, OutcomeStatus, ToolOutcome
from soteria.verification.dafny.expressions import (
    TERM_LIMIT,
    ExpressionEncoder,
    TranslationError,
)
from soteria.verification.dafny.plans import generate_plan
from soteria.verification.dafny.runner import DafnyRunner

ROW = RecordType((("key", P.STRING), ("values", SequenceType(P.INT))))
ROWS = SequenceType(ROW)
SCHEMA = {"rows": ROWS, "x": P.INT}
NAMES = {"rows": "rows", "x": "x"}
VALUES = freeze([{"key": "a", "values": [2, 3]}, {"key": "b", "values": []}])


def row(index):
    return Op(O.AT, (V("rows"), literal(index)))


CONSTANTS = {row(index): Literal(value, ROW) for index, value in enumerate(VALUES)}
# As in the trace encoder, recorded rows come with the lengths of their nested
# sequences, so the unfolded encoding enumerates the same instances.
LENGTHS = {
    V("rows"): 2,
    **{Field(row(index), "values"): len(value["values"]) for index, value in enumerate(VALUES)},
}


def each(kind, predicate):
    return Quantifier(kind, "r", V("rows"), predicate)


KEY, ITEMS = Field(V("r"), "key"), Field(V("r"), "values")
POSITIVE = Op(O.GT, (V("x"), literal(0)))
MIXED = [
    # Decided by recorded rows alone.
    each(Q.ANY, Op(O.EQ, (KEY, literal("a")))),
    each(Q.ALL, Op(O.NE, (KEY, literal("c")))),
    each(Q.COUNT, Op(O.EQ, (Op(O.LENGTH, (ITEMS,)), literal(2)))),
    # Recorded rows combined with a symbolic value, in both operand orders.
    each(Q.ALL, Op(O.OR, (Op(O.EQ, (KEY, literal("a"))), POSITIVE))),
    each(Q.ANY, Op(O.AND, (POSITIVE, Op(O.EQ, (KEY, literal("b")))))),
    each(Q.COUNT, Op(O.OR, (POSITIVE, Op(O.EQ, (KEY, literal("a")))))),
    each(Q.ALL, Quantifier(Q.ALL, "v", ITEMS, Op(O.LT, (V("v"), V("x"))))),
    each(Q.ANY, Quantifier(Q.ANY, "v", ITEMS, Op(O.EQ, (V("v"), V("x"))))),
    Op(O.ADD, (Op(O.LENGTH, (Field(row(0), "values"),)), V("x"))),
    Op(O.AND, (literal(True), POSITIVE)),
    Op(O.OR, (literal(False), POSITIVE)),
]


def test_folded_and_unfolded_encodings_are_equal_in_real_dafny(tmp_path):
    encoder = ExpressionEncoder()
    lines = [
        f"var rows: {encoder.type_name(ROWS)} := {encoder.value(VALUES, ROWS)};",
        "var x: int :| true;",
    ]
    folded_any = False
    for expr in MIXED:
        plain = encoder.encode(expr, SCHEMA, NAMES, sequence_lengths=LENGTHS)
        folded = encoder.encode(
            expr, SCHEMA, NAMES, sequence_lengths=LENGTHS, constants=CONSTANTS
        )
        folded_any |= folded.text != plain.text
        assert plain.constant is None
        lines += [
            f"assert {plain.defined};",
            f"assert {folded.defined};",
            f"assert ({folded.text}) == ({plain.text});",
        ]
    assert folded_any
    result = _verify(
        tmp_path,
        encoder.declarations + "\nghost method Test() {\n" + "\n".join(lines) + "\n}",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_values_decided_by_history_fold_to_the_evaluator_result():
    encoder = ExpressionEncoder()
    bindings = {"rows": VALUES}
    for expr in MIXED[:3]:
        folded = encoder.encode(
            expr, SCHEMA, NAMES, sequence_lengths=LENGTHS, constants=CONSTANTS
        )
        assert folded.constant.value == evaluate(expr, bindings, {"rows": ROWS}).value
        assert folded.text == encoder.value(folded.constant.value, folded.constant.type)


def test_folding_never_drops_a_strict_evaluation_prerequisite():
    encoder = ExpressionEncoder()
    out_of_range = Op(O.AT, (Field(row(0), "values"), literal(5)))
    encoded = encoder.encode(out_of_range, SCHEMA, NAMES, constants=CONSTANTS)
    # The evaluator reports an error here, so nothing is folded and the bounds
    # prerequisite is left for the verifier, which cannot prove it.
    assert encoded.constant is None and "0 <= ((5)) <" in encoded.defined
    hidden = Op(O.AND, (literal(False), Op(O.EQ, (out_of_range, literal(1)))))
    encoded = encoder.encode(hidden, SCHEMA, NAMES, constants=CONSTANTS)
    assert encoded.text == "false" and "0 <= ((5)) <" in encoded.defined
    symbolic = Op(O.AT, (Field(row(0), "values"), V("x")))
    decided = Op(O.OR, (literal(True), Op(O.EQ, (symbolic, literal(1)))))
    encoded = encoder.encode(decided, SCHEMA, NAMES, constants=CONSTANTS)
    assert encoded.text == "true" and "0 <= (x) <" in encoded.defined


def test_constants_apply_only_to_the_exact_supplied_expression():
    encoder = ExpressionEncoder()
    plain = encoder.encode(Field(row(1), "key"), SCHEMA, NAMES, constants={row(0): CONSTANTS[row(0)]})
    assert plain.constant is None and "rows" in plain.text
    assert encoder.encode(Field(row(1), "key"), SCHEMA, NAMES).constant is None


def test_term_limit_counts_what_is_emitted_not_what_was_folded():
    size = TERM_LIMIT // 2
    values = freeze([{"key": "k", "values": []}] * size)
    constants = {row(index): Literal(value, ROW) for index, value in enumerate(values)}
    expr = each(Q.ALL, Op(O.EQ, (KEY, literal("k"))))
    encoder = ExpressionEncoder()
    folded = encoder.encode(
        expr, SCHEMA, NAMES, sequence_lengths={V("rows"): size}, constants=constants
    )
    assert folded.text == "true"
    with pytest.raises(TranslationError, match="limit"):
        encoder.encode(expr, SCHEMA, NAMES, sequence_lengths={V("rows"): size})


# A small application with an airline-style freshness rule: a write needs an
# earlier successful read of the same key with no write attempt for it in between.
KEYED = RecordType((("key", P.STRING),))
READ = ToolDefinition("store.read", KEYED, P.INT, effects=Effects(("store",), ()))
WRITE = ToolDefinition("store.write", KEYED, P.UNIT, effects=Effects((), ("log",)))
TASK = TaskType("store.task")
TOOLS = {READ.id: READ, WRITE.id: WRITE}
FRESH_READ = (
    'all(any(r.index < c.index and r.args.key == c.args.key and all('
    "w.index <= r.index or w.index >= c.index or w.args.key != c.args.key"
    ' for w in attempts["store.write"]) for r in results["store.read"])'
    ' for c in attempts["store.write"])'
)
RULE = Policy(
    "store.fresh",
    "Read a key before writing it, and again after each write",
    (Specification("store.fresh.spec", parse_expression(FRESH_READ, trace_schema(TOOLS, TASK.context))),),
)


def configuration():
    return load_configuration(
        tools=[SimpleNamespace(namespace="store.tools", version="1", types=(), tools=(READ, WRITE))],
        policies=[SimpleNamespace(namespace="store.rules", version="1", types=(), policies=(RULE,))],
        task_types=[TASK],
    )


def events(*calls):
    return tuple(
        CallEvent(
            index,
            CallRequest(f"past{index}", tool.id, {"key": key}),
            ToolOutcome(OutcomeStatus.SUCCESS, 1 if tool is READ else None),
        )
        for index, (tool, key) in enumerate(calls, 1)
    )


WRITE_A = 'def run() -> bool:\n    tool("store.write", key="a")\n    return True\n'
READ_THEN_WRITE = (
    'def run() -> bool:\n    r = tool("store.read", key="a")\n'
    '    tool("store.write", key="a")\n    return True\n'
)
BRANCH = (
    'def run() -> bool:\n    r = tool("store.read", key="a")\n    if r > 0:\n'
    '        tool("store.write", key="a")\n    else:\n        tool("store.write", key="b")\n'
    "    return True\n"
)
GUARDED = (
    'def run() -> bool:\n    r = tool("store.read", key="a")\n    if r > 0:\n'
    '        tool("store.write", key="a")\n    return True\n'
)
TWICE = (
    'def run() -> bool:\n    r = tool("store.read", key="a")\n    tool("store.write", key="a")\n'
    '    tool("store.write", key="a")\n    return True\n'
)
REFRESHED = (
    'def run() -> bool:\n    r = tool("store.read", key="a")\n    tool("store.write", key="a")\n'
    '    s = tool("store.read", key="a")\n    tool("store.write", key="a")\n    return True\n'
)
CASES = {
    "fresh history read": (events((READ, "a")), WRITE_A, True),
    "no read at all": ((), WRITE_A, False),
    "read of another key": (events((READ, "b")), WRITE_A, False),
    "history read made stale by a history write": (events((READ, "a"), (WRITE, "a")), WRITE_A, False),
    "stale history refreshed by the plan": (events((READ, "a"), (WRITE, "a")), READ_THEN_WRITE, True),
    "write to another key keeps the read fresh": (
        events((READ, "a"), (READ, "b"), (WRITE, "b")),
        WRITE_A,
        True,
    ),
    "a breach in the recorded history is never proved away": (
        events((READ, "a"), (WRITE, "b")),
        WRITE_A,
        False,
    ),
    "one branch writes an unread key": ((), BRANCH, False),
    "branch read in history": (events((READ, "b")), BRANCH, True),
    "guarded write": ((), GUARDED, True),
    "second write without a new read": ((), TWICE, False),
    "second write after a new read": (events((READ, "a"), (WRITE, "a")), REFRESHED, True),
}


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
@pytest.mark.parametrize("name", CASES)
def test_plan_verdicts_agree_with_and_without_folding(name):
    history, source, expected = CASES[name]
    snapshot = configuration()
    plan = parse_plan(source, plan_id="store.plan", tools=TOOLS).plan
    runner = DafnyRunner(timeout_seconds=60)
    reports = {}
    for fold in (True, False):
        program = generate_plan(snapshot, plan, TASK.id, {}, {}, history, fold_history=fold)
        reports[fold] = runner.verify(program)
    assert reports[True].proved is expected, reports[True].diagnostics
    assert reports[False].proved is expected, reports[False].diagnostics
    # Folding changes text only: the obligation manifest is identical.
    assert [
        (item.kind, item.subject, item.phase) for item in reports[True].program.obligations
    ] == [(item.kind, item.subject, item.phase) for item in reports[False].program.obligations]
    if not expected:
        assert {
            failure_subject
            for failure in reports[True].failures
            for failure_subject in failure.obligations
        }


@pytest.mark.skipif(not os.environ.get("SOTERIA_DAFNY"), reason="Requires real Dafny")
def test_airline_segment_against_recorded_cancellations_keeps_its_verdicts():
    from benchmarks.proof_latency import SEGMENT, history
    from benchmarks.tau2_airline.bridge import make_engine
    from benchmarks.tau2_airline.catalog import TOOL_MAP
    from benchmarks.tau2_airline.policies import TASK as AIRLINE
    from soteria.verification.reports import failure_diagnostics

    engine = make_engine()
    recorded = history(engine, 2)
    runner = DafnyRunner(timeout_seconds=60)

    def verify(source):
        plan = parse_plan(source, plan_id="airline.next", tools=TOOL_MAP).plan
        return runner.verify(generate_plan(engine.snapshot, plan, AIRLINE.id, {}, {}, recorded))

    assert verify(SEGMENT).proved
    # Flown checks recorded for other reservations cannot stand in for this one.
    unchecked = verify(
        'def run() -> bool:\n    r = tool("airline.get_reservation_details", reservation_id="NEXT")\n'
        '    if r.status == "" and r.cabin == "business":\n'
        '        c = tool("airline.cancel_reservation", reservation_id="NEXT")\n'
        "        return True\n    halt()\n"
    )
    assert not unchecked.proved
    subjects = {item["subject"] for item in failure_diagnostics(unchecked)}
    assert "tau2.cancel_no_flown_segments.spec" in subjects
    # A reservation already cancelled in the recorded history cannot be cancelled
    # again on the strength of its earlier lookup.
    repeated = verify(
        'def run() -> bool:\n    c = tool("airline.cancel_reservation", reservation_id="R0")\n'
        "    return True\n"
    )
    assert not repeated.proved
