"""An expression's text parses back to the expression."""

import pytest

from benchmarks.tau2_airline.plans import AirlinePlans
from benchmarks.tau2_airline.policies import POLICIES
from benchmarks.tau2_retail.plans import PROCEDURES
from soteria.authoring import parse_expression
from soteria.language.expressions import (
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
)
from soteria.language.printing import atoms, expression_text
from soteria.language.types import Primitive, RecordType, SequenceType

ITEM = RecordType((("id", Primitive.STRING), ("n", Primitive.INT), ("ok", Primitive.BOOL)))
SCHEMA = {
    "a": Primitive.BOOL,
    "b": Primitive.BOOL,
    "c": Primitive.BOOL,
    "x": Primitive.INT,
    "y": Primitive.INT,
    "s": Primitive.STRING,
    "r": ITEM,
    "items": SequenceType(ITEM),
    "names": SequenceType(Primitive.STRING),
}
WRITTEN = (
    "a and b and c",
    "a or b and c",
    "(a or b) and c",
    "a and (b or c)",
    "not (a and b) or c",
    "not a and not (b or c)",
    "x + y * 2 - 3 >= 0",
    "(x + y) * (2 - y) == x - (y - 1)",
    "x - y - 1 < 0",
    'r.id == "a\\"b" and r.n != 0',
    'r == {"id": "k", "n": 1, "ok": True}',
    "len(items) > 0 and items[0].ok",
    "all(i.n >= 0 and any(n == i.id for n in names) for i in items)",
    "count(i.ok for i in items) <= 1",
    'concat(names, singleton("z")) != names',
    'names == ["p", "q"]',
    "(a == b) == c",
    "not not a",
)


@pytest.mark.parametrize("text", WRITTEN)
def test_text_parses_back_to_the_same_expression(text):
    expr = parse_expression(text, SCHEMA)
    printed = expression_text(expr)
    assert parse_expression(printed, SCHEMA) == expr
    # Printing is stable: the printed text prints as itself.
    assert expression_text(parse_expression(printed, SCHEMA)) == printed


def test_written_forms_keep_their_parentheses_and_no_more():
    for text in ("a and b and c", "a or b and c", "(a or b) and c", "x - y - 1 < 0"):
        assert expression_text(parse_expression(text, SCHEMA)) == text
    assert expression_text(parse_expression("a and (b and c)", SCHEMA)) == "a and (b and c)"
    assert expression_text(parse_expression("x - (y - 1) > 0", SCHEMA)) == "x - (y - 1) > 0"


def test_every_library_guard_and_contract_prints_and_parses_back():
    count = 0
    for plan in (*AirlinePlans.plans, *PROCEDURES):
        schema = dict(plan.variables.fields) | dict(plan.parameters.fields)
        for state in plan.states:
            for transition in state.transitions:
                printed = expression_text(transition.guard)
                assert parse_expression(printed, schema) == transition.guard, printed
                count += 1
    assert count > 300


def test_rule_formulas_print():
    for policy in POLICIES:
        for spec in policy.specifications:
            assert expression_text(spec.formula)


def generated(number, source, predicate):
    """A quantifier as plan parsing leaves it: its variable renamed."""
    name = f"_soteria_q_{number}"
    return Quantifier(QuantifierKind.ANY, name, source, predicate(Variable(name)))


def test_generated_names_can_be_replaced_and_bound_variables_get_short_names():
    expr = Operation(Operator.AND, (Variable("local3"), Variable("b")))
    assert expression_text(expr, {"local3": "unflown"}) == "unflown and b"
    # A name the author wrote is kept.
    written = parse_expression("any(i.ok for i in items) and a", SCHEMA)
    assert expression_text(written) == "any(i.ok for i in items) and a"
    # Plan parsing replaces a bound variable's name; the text gives it the first
    # short one that no variable in sight has.
    quantified = generated(0, Variable("items"), lambda row: Field(row, "ok"))
    assert expression_text(quantified) == "any(x.ok for x in items)"
    assert expression_text(quantified, {"items": "x"}) == "any(y.ok for y in x)"
    nested = generated(
        0,
        Variable("items"),
        lambda row: generated(
            1, Variable("names"), lambda name: Operation(Operator.EQ, (name, Field(row, "id")))
        ),
    )
    assert expression_text(nested) == "any(any(y == x.id for y in names) for x in items)"


def test_atoms_are_the_parts_of_a_boolean_combination_listed_once():
    expr = parse_expression("a and (x > 0 or not (b and x > 0)) and any(i.ok for i in items)", SCHEMA)
    assert [expression_text(part) for part in atoms(expr)] == [
        "a",
        "x > 0",
        "b",
        "any(i.ok for i in items)",
    ]
