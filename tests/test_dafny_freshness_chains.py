"""The freshness condition of an ``and``/``or`` chain is stated once (design D29).

``a and b and c`` is parsed into nested pairs. Written per pair, the condition
under which the left operand is known appears twice at each level, so the text
doubles with every operand. A chain is instead one operation: every operand is
known, or one that is known decides the result. The two are equivalent, which the
first test checks against the runtime evaluator on every assignment.
"""

import itertools
import os
import random
import shutil
from types import SimpleNamespace

import pytest

from soteria import Effects, TaskType, ToolDefinition, load_configuration
from soteria.authoring import parse_expression, parse_plan
from soteria.language.expressions import evaluate
from soteria.language.types import Primitive, RecordType
from soteria.runtime.session import Session
from soteria.verification.dafny.expressions import ExpressionEncoder
from soteria.verification.dafny.runner import DafnyRunner
from soteria.verification.service import VerificationService

VALUES = tuple(f"x{i}" for i in range(6))
SCHEMA = dict.fromkeys(VALUES, Primitive.BOOL)
NAMES = {name: name for name in VALUES}
# x1 and x2 come from the same observation; x4 is always available.
AVAILABILITY = {"x0": "k0", "x1": "k1", "x2": "k1", "x3": "k3", "x5": "k5"}
FLAGS = ("k0", "k1", "k3", "k5")

WRITTEN = (
    "x0 and x1",
    "x0 or x1",
    "x0 and x1 and x3 and x5",
    "x0 and x1 and x2 and x3 and x4 and x5",
    "x0 or x1 or x2 or x3 or x4 or x5",
    "x0 and (x1 and (x3 and (x4 and x5)))",
    "(x0 and x1) and (x3 and x5)",
    "(x0 or x1) and (x3 or x4) and x5",
    "x0 and x1 or x3 and x5 or x4",
    "not (x0 and x1 and x3) or x5",
    "not (x0 or x1 or x3) and not x5 and x4",
    "x1 and x2 and x1",
    "x4 and x1 and x2",
    "x4 or x4 and x4",
    "(x0 and x1 and x3) == (x4 or x5 or x0)",
    "x0 and True and x3",
    "x0 and False and x3",
    "x0 or True or x3",
    "(x0 and x1 and (x3 or x5 or (x0 and x2 and x4))) or x1",
)


def generated(count, seed=29):
    """Random nests of ``and``, ``or`` and ``not`` over the six values."""
    choose = random.Random(seed)

    def tree(depth):
        if depth == 0 or choose.random() < 0.25:
            return choose.choice(VALUES)
        if choose.random() < 0.15:
            return f"(not {tree(depth - 1)})"
        operator = choose.choice((" and ", " or "))
        return "(" + operator.join(tree(depth - 1) for _ in range(choose.randint(2, 4))) + ")"

    return tuple(tree(4) for _ in range(count))


def encode(text, availability=AVAILABILITY, schema=SCHEMA, names=NAMES):
    encoded = ExpressionEncoder().encode(
        parse_expression(text, schema), schema, names, availability=availability
    )
    assert encoded.defined == "true"
    return encoded


def python(text):
    """A Dafny Boolean formula over ``&&``, ``||``, ``!`` and ``==`` as Python.

    The encoder parenthesizes every operand, so the looser binding of ``not``
    does not change the reading.
    """
    assert "==>" not in text and "!=" not in text
    text = text.replace("&&", " and ").replace("||", " or ").replace("!", " not ")
    return compile(text.strip(), "<formula>", "eval")


@pytest.mark.parametrize("text", WRITTEN + generated(80))
def test_a_chain_is_known_exactly_when_the_evaluator_knows_it(text):
    expr = parse_expression(text, SCHEMA)
    encoded = encode(text)
    available, value = python(encoded.available), python(encoded.text)
    for bits in itertools.product((False, True), repeat=len(FLAGS) + len(VALUES)):
        flags = dict(zip(FLAGS, bits))
        values = dict(zip(VALUES, bits[len(FLAGS) :]))
        # A value whose observation is stale is not bound; the proof still has
        # some value for it, which must not matter.
        bound = {
            name: item
            for name, item in values.items()
            if name not in AVAILABILITY or flags[AVAILABILITY[name]]
        }
        expected = evaluate(expr, bound, SCHEMA)
        scope = {**flags, **values, "true": True, "false": False}
        assert eval(available, {}, scope) is expected.known, (text, flags, values)
        if expected.known:
            assert eval(value, {}, scope) is expected.value, (text, flags, values)


def test_a_chain_of_two_is_written_as_before():
    assert encode("x0 and x1").available == (
        "((k0) && (k1)) || ((k0) && (!(x0))) || ((k1) && (!(x1)))"
    )
    assert encode("x0 or x1").available == "((k0) && (k1)) || ((k0) && ((x0))) || ((k1) && ((x1)))"


def test_each_operand_of_a_chain_adds_one_term():
    assert encode("x0 and x1 and x3 and x5").available == (
        "((k0) && (k1) && (k3) && (k5))"
        " || ((k0) && (!(x0))) || ((k1) && (!(x1))) || ((k3) && (!(x3))) || ((k5) && (!(x5)))"
    )
    # Operands that share one condition need no term: ``X || (X && d)`` is ``X``.
    assert encode("x1 and x2 and x1").available == "(k1)"
    # An operand that is always available decides the chain on its own.
    assert encode("x4 and x1 and x2").available == "((k1)) || ((true) && (!(x4)))"


def test_the_condition_grows_linearly_with_the_chain():
    names = tuple(f"v{i:02d}" for i in range(24))
    schema = dict.fromkeys(names, Primitive.BOOL)
    availability = {name: "k" + name[1:] for name in names}

    def size(count, joiner=" and "):
        text = joiner.join(names[:count])
        return len(encode(text, availability, schema, {name: name for name in names}).available)

    # Written per pair this was 152, 1,094, 21,230 and 345,612 bytes for a guard
    # over 2, 4, 8 and 12 call results.
    step = size(3) - size(2)
    assert step < 40
    assert [size(count) - size(count - 1) for count in range(4, 25)] == [step] * 21
    assert size(24, " or ") < size(24)
    # Alternating operators still repeat the inner condition, once per level.
    mixed = "(v00 and v01 and v02 and v03) or (v04 and v05 and v06 and v07)"
    flat = len(encode(mixed, availability, schema, {name: name for name in names}).available)
    assert flat < 3 * size(8)


READS = tuple("abcdef")


def scenario(guard, *, before_guard=""):
    """Six reads of six resources, an optional step, then one guard over them all."""
    def tool(name, reads, writes):
        return ToolDefinition(
            f"chain.{name}", RecordType(), Primitive.BOOL, effects=Effects(reads, writes)
        )

    tools = tuple(tool(f"read_{name}", (name,), ()) for name in READS)
    tools += (tool("write_a", (), ("a",)),)
    task = TaskType("chain.task")
    snapshot = load_configuration(
        tools=[SimpleNamespace(namespace="chain.tools", version="1", types=(), tools=tools)],
        task_types=(task,),
    )
    reads = "\n".join(f'    {name} = tool("chain.read_{name}")' for name in READS)
    source = (
        f"def run() -> bool:\n{reads}\n{before_guard}"
        f"    if {guard}:\n        return True\n    return False\n"
    )
    plan = parse_plan(source, plan_id="chain.plan", tools={tool.id: tool for tool in tools}).plan
    return snapshot, task, plan


@pytest.fixture(scope="module")
def runner():
    executable = os.environ.get("SOTERIA_DAFNY") or shutil.which("dafny")
    if not executable:
        pytest.skip("Install Dafny or set SOTERIA_DAFNY")
    return DafnyRunner(executable)


def verify(runner, guard, **options):
    snapshot, task, plan = scenario(guard, **options)
    report = Session(
        snapshot, task.id, verification=VerificationService(snapshot, runner)
    ).verify(plan).report
    blamed = {
        item.kind
        for item in report.program.obligations
        if any(item.id in failure.obligations for failure in report.failures)
    }
    freshness = [
        len(report.program.source.split("\n")[line - 1])
        for item in report.program.obligations
        if item.kind == "freshness"
        for line in item.lines
    ]
    return report, blamed, freshness


ALL = " and ".join(READS)
WRITE = '    w = tool("chain.write_a")\n'


def test_a_long_guard_over_fresh_reads_is_proved(runner):
    report, _, freshness = verify(runner, ALL)
    assert report.proved, report.diagnostics
    # 5,078 bytes when written per pair.
    assert freshness and max(freshness) < 600


def test_one_stale_operand_in_a_long_guard_is_still_rejected(runner):
    report, blamed, _ = verify(runner, ALL, before_guard=WRITE)
    assert not report.proved
    assert blamed == {"freshness"}
    for guard in (" or ".join(READS), "(a or b or c) and (d or e or f)"):
        report, blamed, _ = verify(runner, guard, before_guard=WRITE)
        assert not report.proved, guard
        assert blamed == {"freshness"}, guard


def test_reading_again_restores_the_guard(runner):
    again = WRITE + '    a = tool("chain.read_a")\n'
    report, _, _ = verify(runner, ALL, before_guard=again)
    assert report.proved, report.diagnostics


@pytest.mark.parametrize(
    "guard",
    [
        "a and b and c and False and e and f",
        "False and a and b and c",
        "a or b or c or d or e or True",
        "b and c and (d or True or a) and e",
    ],
)
def test_a_known_operand_that_decides_a_long_chain_hides_a_stale_one(runner, guard):
    """As for a pair: the evaluator does not need the stale value either."""
    report, _, _ = verify(runner, guard, before_guard=WRITE)
    assert report.proved, report.diagnostics
