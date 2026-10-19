import pytest

from soteria.authoring import (
    Field,
    Operation,
    Operator,
    Primitive,
    Quantifier,
    QuantifierKind,
    Variable,
    literal,
)
from soteria.language.expressions import evaluate
from soteria.language.types import SequenceType
from soteria.language.values import dumps, loads
from soteria.runtime.provenance import (
    EvidenceExpression,
    ResultReference,
    compose_evidence,
    evidence_data,
    evidence_from_data,
)


def test_result_fields_and_equal_literals_have_different_derivations():
    result = EvidenceExpression.from_result("lookup", ("email",))
    equal_literal = EvidenceExpression.from_value("same@example.test", Primitive.STRING)
    assert evidence_data(result) != evidence_data(equal_literal)
    assert evidence_from_data(loads(dumps(evidence_data(result)))) == result
    assert equal_literal.sources == ()


def test_composition_preserves_distinct_calls_and_repeated_source_reuse():
    first, second = (EvidenceExpression.from_result(name) for name in ("first", "second"))
    difference = compose_evidence(
        Operation(Operator.SUB, (Variable("x"), Variable("y"))), {"x": first, "y": second}
    )
    assert {source.call_id for _, source in difference.sources} == {"first", "second"}
    values = {name: 7 if source.call_id == "first" else 2 for name, source in difference.sources}
    assert (
        evaluate(difference.expression, values, {name: Primitive.INT for name in values}).value == 5
    )
    reused = compose_evidence(Operation(Operator.ADD, (Variable("x"), Variable("x"))), {"x": first})
    assert len(reused.sources) == 1
    nested = compose_evidence(Field(Variable("record"), "field"), {"record": first})
    assert nested.expression == Field(Variable("_evidence0"), "field")


def test_quantifier_binding_cannot_capture_a_substituted_result_reference():
    expr = Quantifier(
        QuantifierKind.ALL,
        "_evidence0",
        Variable("items"),
        Operation(Operator.EQ, (Variable("_evidence0"), Variable("expected"))),
    )
    recipe = compose_evidence(
        expr,
        {
            "items": EvidenceExpression.from_value((7, 7), SequenceType(Primitive.INT)),
            "expected": EvidenceExpression.from_result("read"),
        },
    )
    assert recipe.expression.variable != "_evidence0"
    assert evaluate(recipe.expression, {"_evidence0": 7}, {"_evidence0": Primitive.INT}).is_true
    assert not evaluate(recipe.expression, {"_evidence0": 8}, {"_evidence0": Primitive.INT}).is_true


def test_unused_source_claims_and_missing_sources_do_not_fabricate_derivation():
    with pytest.raises(ValueError, match="unused source"):
        EvidenceExpression(literal(7), (("unused", ResultReference("read")),))
    with pytest.raises(ValueError, match="free variable"):
        EvidenceExpression(Variable("missing"))
    with pytest.raises(ValueError, match="Missing derivations"):
        compose_evidence(Variable("x"), {})


@pytest.mark.parametrize("path", [(True,), (-1,), (1.5,), (object(),)])
def test_reference_paths_do_not_coerce_nonindices(path):
    with pytest.raises(ValueError):
        ResultReference("read", path)
