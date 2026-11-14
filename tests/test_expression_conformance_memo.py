"""Conformance reuse must preserve the uncached eager evaluator's semantics."""

import gc
import weakref

import pytest

import soteria.language.expressions as expressions
from soteria.language.expressions import (
    Evaluation,
    Field,
    Operation,
    Operator,
    Quantifier,
    QuantifierKind,
    Variable,
    evaluate,
    infer_type,
    literal,
)
from soteria.language.types import Primitive, RecordType, SequenceType
from soteria.language.values import FrozenMap, freeze


def op(operator, *operands):
    return Operation(operator, operands)


def uncached(expr, bindings, schema):
    try:
        infer_type(expr, schema)
        return expressions._evaluate(expr, bindings, schema)
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        return Evaluation(error=str(exc))


def nested_quantifiers(size, kind=QuantifierKind.ALL):
    item_type = RecordType((("payload", SequenceType(Primitive.INT)),))
    root_type = RecordType((("items", SequenceType(item_type)),))
    items = Field(Variable("results"), "items")
    predicate = op(Operator.GE, op(Operator.LENGTH, items), literal(0))
    expression = Quantifier(
        kind, "outer", items, Quantifier(QuantifierKind.ALL, "inner", items, predicate)
    )
    bindings = {"results": freeze({"items": [{"payload": [1, 2]} for _ in range(size)]})}
    return expression, bindings, {"results": root_type}


@pytest.mark.parametrize("kind", tuple(QuantifierKind))
def test_nested_quantifiers_reuse_validation_without_skipping_predicates(monkeypatch, kind):
    expr, bindings, schema = nested_quantifiers(8, kind)
    original = expressions.conforms
    checked = []

    def counted(value, typ):
        checked.append((value, typ))
        return original(value, typ)

    monkeypatch.setattr(expressions, "conforms", counted)
    expected = uncached(expr, bindings, schema)
    assert len(checked) == 1 + 8 + 8 * 8
    checked.clear()
    assert evaluate(expr, bindings, schema) == expected
    assert len(checked) == 1


@pytest.mark.parametrize("kind", (QuantifierKind.ALL, QuantifierKind.ANY, QuantifierKind.COUNT))
def test_late_quantifier_error_is_not_hidden_by_earlier_decisive_value(kind):
    typ = RecordType((("items", SequenceType(SequenceType(Primitive.INT))),))
    items = Field(Variable("row"), "items")
    predicate = op(Operator.EQ, op(Operator.AT, Variable("item"), literal(0)), literal(1))
    expr = Quantifier(kind, "item", items, predicate)
    bindings = {"row": freeze({"items": [[1], []]})}
    result = evaluate(expr, bindings, {"row": typ})
    assert result == uncached(expr, bindings, {"row": typ})
    assert result.error == "Sequence index out of bounds"


def test_quantifier_bindings_keep_their_own_types_and_shadowing_is_rejected():
    left = Quantifier(
        QuantifierKind.ALL,
        "item",
        literal([1, 1], SequenceType(Primitive.INT)),
        op(Operator.EQ, Variable("item"), literal(1)),
    )
    right = Quantifier(
        QuantifierKind.ALL,
        "item",
        literal([True, True], SequenceType(Primitive.BOOL)),
        Variable("item"),
    )
    expr = op(Operator.AND, left, right)
    assert evaluate(expr, {}, {}) == uncached(expr, {}, {})
    assert evaluate(expr, {}, {}).is_true
    schema = {"item": Primitive.INT}
    assert evaluate(left, {"item": 1}, schema) == uncached(left, {"item": 1}, schema)
    assert "shadows" in evaluate(left, {"item": 1}, schema).error


@pytest.mark.parametrize("operator,decisive", [(Operator.AND, False), (Operator.OR, True)])
def test_reused_record_does_not_hide_eager_errors_or_change_missing_logic(operator, decisive):
    row_type = RecordType((("items", SequenceType(Primitive.INT)),))
    schema = {"row": row_type, "missing": Primitive.BOOL}
    bindings = {"row": freeze({"items": []})}
    bad = op(
        Operator.EQ,
        op(Operator.AT, Field(Variable("row"), "items"), literal(0)),
        literal(0),
    )
    for other in (bad, Variable("missing")):
        expr = op(operator, literal(decisive), other)
        assert evaluate(expr, bindings, schema) == uncached(expr, bindings, schema)
    assert evaluate(op(operator, literal(decisive), bad), bindings, schema).error
    assert evaluate(op(operator, literal(decisive), Variable("missing")), bindings, schema).known


def test_value_identity_does_not_conflate_declared_types_or_cache_failed_checks():
    memo = expressions._ConformanceMemo()
    value = freeze({"value": True})
    boolean = RecordType((("value", Primitive.BOOL),))
    integer = RecordType((("value", Primitive.INT),))
    assert memo.conforms(value, boolean)
    assert not memo.conforms(value, integer)
    assert memo.conforms(value, boolean)
    assert len(memo._validated) == 1
    assert (id(value), id(integer)) not in memo._validated


@pytest.mark.parametrize("sequence", [False, True])
def test_mutable_external_bindings_are_refrozen_on_every_variable_use(sequence):
    class ChangingBindings(dict):
        def __init__(self):
            self.reads = 0
            self.row = {"value": 1}
            super().__init__(row=(self.row,) if sequence else self.row)

        def __getitem__(self, key):
            self.reads += 1
            if self.reads == 2:
                self.row["value"] = True
            return super().__getitem__(key)

    row_type = RecordType((("value", Primitive.INT),))
    schema = {"row": SequenceType(row_type) if sequence else row_type}
    row = op(Operator.AT, Variable("row"), literal(0)) if sequence else Variable("row")
    expr = op(Operator.EQ, Field(row, "value"), Field(row, "value"))
    result = evaluate(expr, ChangingBindings(), schema)
    assert result == uncached(expr, ChangingBindings(), schema)
    assert "does not conform" in result.error
    memo = expressions._ConformanceMemo()
    with pytest.raises(TypeError, match="does not conform"):
        expressions._evaluate(expr, ChangingBindings(), schema, memo)
    assert not memo._validated


@pytest.mark.parametrize("nested", [False, True])
def test_record_subclasses_are_never_reused_even_inside_exact_frozen_records(nested):
    class MutableRecord(FrozenMap):
        current = 1

        def __getitem__(self, key):
            return type(self).current

    child = MutableRecord((("value", 1),))
    child_type = RecordType((("value", Primitive.INT),))
    value = freeze({"child": child}) if nested else child
    typ = RecordType((("child", child_type),)) if nested else child_type
    memo = expressions._ConformanceMemo()
    assert memo.conforms(value, typ)
    MutableRecord.current = True
    assert not memo.conforms(value, typ)
    assert not memo._validated


@pytest.mark.parametrize("nested", [False, True])
def test_type_subclasses_are_not_cached(nested):
    class ChangingType(RecordType):
        current = (("value", Primitive.INT),)

        def __getattribute__(self, name):
            return type(self).current if name == "fields" else super().__getattribute__(name)

    child_type = ChangingType()
    typ = RecordType((("children", SequenceType(child_type)),)) if nested else child_type
    value = freeze({"children": [{"value": 1}]}) if nested else freeze({"value": 1})
    memo = expressions._ConformanceMemo()
    assert memo.conforms(value, typ)
    ChangingType.current = (("value", Primitive.BOOL),)
    assert not memo.conforms(value, typ)
    assert not memo._validated


def test_memo_is_bounded_retains_identity_references_and_disposes_after_evaluation(monkeypatch):
    typ = RecordType((("value", Primitive.INT),))
    values = [freeze({"value": i}) for i in range(4)]
    memo = expressions._ConformanceMemo(limit=2)
    for value in values:
        assert memo.conforms(value, typ)
    assert len(memo._validated) == 2
    for value in values[:2]:
        kept_value, kept_type = memo._validated[(id(value), id(typ))]
        assert kept_value is value and kept_type is typ

    references = []

    class TrackedMemo(expressions._ConformanceMemo):
        def __init__(self):
            super().__init__()
            references.append(weakref.ref(self))

    monkeypatch.setattr(expressions, "_ConformanceMemo", TrackedMemo)
    expr, bindings, schema = nested_quantifiers(2)
    for _ in range(2):
        assert evaluate(expr, bindings, schema).is_true
    gc.collect()
    assert len(references) == 2
    assert all(reference() is None for reference in references)
