import pytest
from test_dafny_expressions import _verify

from soteria.authoring import PlanSyntaxError, parse_expression
from soteria.language.encoding import expression_data, expression_from_data
from soteria.language.expressions import Variable, evaluate, infer_type
from soteria.language.types import Primitive, SequenceType
from soteria.verification.dafny.expressions import ExpressionEncoder

SCHEMA = {"values": SequenceType(Primitive.INT)}


@pytest.mark.parametrize("values,expected", [((), 0), ((1, 1, -2, 3), 3), ((-1, -1), 0)])
def test_count_counts_occurrences_and_round_trips(values, expected):
    expr = parse_expression("count(x > 0 for x in values)", SCHEMA)
    assert infer_type(expr, SCHEMA) == Primitive.INT
    assert expression_from_data(expression_data(expr)) == expr
    assert evaluate(expr, {"values": values}, SCHEMA).value == expected


def test_count_requires_complete_evidence_and_never_hides_errors():
    schema = SCHEMA | {"threshold": Primitive.INT}
    expr = parse_expression("count(x > threshold for x in values)", schema)
    assert evaluate(expr, {"values": ()}, schema).value == 0
    assert evaluate(expr, {"values": (1,)}, schema).missing == frozenset({"threshold"})
    broken = parse_expression("count(values[9] == x for x in values)", SCHEMA)
    assert evaluate(broken, {"values": (1,)}, SCHEMA).error
    with pytest.raises(PlanSyntaxError):
        parse_expression("count(x for x in values)", SCHEMA)


def test_symbolic_and_expanded_count_agree_with_dafny(tmp_path):
    encoder = ExpressionEncoder()
    assertions = []
    for source in ("count(x > 0 for x in values)", "count(True for x in values)"):
        expr = parse_expression(source, SCHEMA)
        for values in ((), (1, 1, -2, 3)):
            actual = evaluate(expr, {"values": values}, SCHEMA).value
            for lengths in ({}, {Variable("values"): len(values)}):
                encoded = encoder.encode(expr, SCHEMA, {"values": "xs"}, sequence_lengths=lengths)
                assertions.append(
                    "{ var xs: seq<int> := "
                    + encoder.value(values, SCHEMA["values"])
                    + ";\n"
                    + f"assert {encoded.defined}; assert ({encoded.text}) == {actual}; }}"
                )
    result = _verify(
        tmp_path,
        encoder.declarations + "\nghost method Check() {\n" + "\n".join(assertions) + "\n}",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_count_helper_is_in_the_complete_verification_manifest():
    import os

    from soteria.verification.dafny.runner import DafnyRunner
    from soteria.verification.reports import Obligation, VerificationProgram

    if not os.environ.get("SOTERIA_DAFNY"):
        pytest.skip("Set SOTERIA_DAFNY for real verifier checks")
    encoder = ExpressionEncoder()
    encoded = encoder.encode(
        parse_expression("count(x > 0 for x in values)", SCHEMA), SCHEMA, {"values": "xs"}
    )
    program = VerificationProgram(
        encoder.declarations
        + "\nghost method VerifyPlan() { var xs: seq<int> := [1, -1, 1];\n"
        + f"assert {encoded.defined}; assert ({encoded.text}) == 2; }}",
        (Obligation("count", "policy", "count"),),
        (),
        {},
        symbols=("VerifyPlan", *encoder.helper_symbols),
    )
    report = DafnyRunner().verify(program)
    assert report.proved, report.diagnostics
