import pytest

from soteria.language.types import (
    Primitive,
    RecordType,
    SequenceType,
    conforms,
    type_data,
    type_from_data,
)
from soteria.language.values import (
    FrozenMap,
    UnsupportedValue,
    dumps,
    fingerprint,
    freeze,
    loads,
    thaw,
    value_equal,
    value_key,
)


def test_evidence_is_detached_from_host_mutation():
    raw = {"items": [{"id": 1}], "ok": True}
    evidence = freeze(raw)
    raw["items"][0]["id"] = 7
    copy = thaw(evidence)
    copy["items"].append({"id": 9})
    assert dumps(evidence) == '{"items":[{"id":1}],"ok":true}'


def test_canonical_order_and_round_trip():
    left = freeze({"b": [None, "\u2603", -42], "a": True})
    right = freeze({"a": True, "b": (None, "\u2603", -42)})
    assert left == right
    assert hash(left) == hash(right)
    assert fingerprint(left) == fingerprint(right)
    assert loads(dumps(left)) == left


def test_bool_is_not_an_integer_for_matching():
    assert not value_equal(True, 1)
    assert freeze({"x": True}) != freeze({"x": 1})
    assert len({freeze({"x": True}), freeze({"x": 1})}) == 2
    assert value_key(freeze([True])) != value_key(freeze([1]))
    assert fingerprint(True) != fingerprint(1)


@pytest.mark.parametrize("value", [1.0, float("nan"), {1: "x"}, {1, 2}, object()])
def test_unsupported_external_values_are_rejected(value):
    with pytest.raises(UnsupportedValue):
        freeze(value)


@pytest.mark.parametrize("source", ['{"id":1,"id":2}', '{"x":1.5}', "[NaN]"])
def test_decoder_rejects_duplicate_keys_and_unsupported_numbers(source):
    with pytest.raises(UnsupportedValue):
        loads(source)


def test_direct_record_construction_also_freezes_nested_values():
    values = [1, 2]
    record = FrozenMap((("values", values),))
    values.append(3)
    assert record["values"] == (1, 2)


def test_structural_type_validation_is_exact():
    schema = RecordType((("id", Primitive.INT), ("tags", SequenceType(Primitive.STRING))))
    assert conforms(freeze({"id": 1, "tags": ["a"]}), schema)
    for raw in ({"id": True, "tags": []}, {"id": 1}, {"id": 1, "tags": [], "extra": 2}):
        assert not conforms(freeze(raw), schema)
    assert type_from_data(loads(dumps(type_data(schema)))) == schema


def test_invalid_type_definitions_fail_at_construction():
    with pytest.raises(ValueError, match="Duplicate"):
        RecordType((("id", Primitive.INT), ("id", Primitive.STRING)))
    with pytest.raises(TypeError, match="Unsupported"):
        SequenceType("anything")
    with pytest.raises(ValueError):
        type_from_data(freeze({"record": {}, "ignored": True}))


def test_schema_does_not_retain_mutable_field_pairs():
    field = ["id", Primitive.INT]
    schema = RecordType([field])
    field[1] = Primitive.BOOL
    assert conforms(freeze({"id": 1}), schema)
    assert not conforms(freeze({"id": True}), schema)


def test_serializer_cannot_bypass_value_validation():
    with pytest.raises(UnsupportedValue):
        dumps(1.5)


def test_cycles_are_reported_as_unsupported_values():
    record = {}
    sequence = [record]
    record["back"] = sequence
    with pytest.raises(UnsupportedValue, match="Cyclic"):
        freeze(record)


def test_shared_but_acyclic_host_values_are_copied():
    shared = [1, 2]
    value = freeze({"a": shared, "b": shared})
    shared.clear()
    assert value == freeze({"a": [1, 2], "b": [1, 2]})
