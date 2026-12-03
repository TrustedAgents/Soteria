"""Closed expression language with explicit missing evidence and errors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

from soteria.language.types import Primitive, RecordType, SequenceType, Type, conforms, require_type
from soteria.language.values import FrozenMap, Value, freeze, value_equal


@dataclass(frozen=True, slots=True)
class Literal:
    value: Value
    type: Type

    def __post_init__(self) -> None:
        require_type(self.type)
        value = freeze(self.value)
        if not conforms(value, self.type):
            raise TypeError("Literal does not conform to its declared type")
        object.__setattr__(self, "value", value)


@dataclass(frozen=True, slots=True)
class Variable:
    name: str

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise ValueError("Variable name must be a nonempty string")


@dataclass(frozen=True, slots=True)
class Field:
    record: Expr
    name: str

    def __post_init__(self) -> None:
        require_expr(self.record)
        if type(self.name) is not str or not self.name:
            raise ValueError("Field name must be a nonempty string")


@dataclass(frozen=True, slots=True)
class Record:
    fields: tuple[tuple[str, Expr], ...] = ()

    def __post_init__(self):
        fields = tuple((name, expr) for name, expr in self.fields)
        if any(type(name) is not str or not name for name, _ in fields):
            raise ValueError("Record field names must be nonempty strings")
        if len({name for name, _ in fields}) != len(fields):
            raise ValueError("Duplicate record expression field")
        for _, expr in fields:
            require_expr(expr)
        object.__setattr__(self, "fields", tuple(sorted(fields)))


class Operator(str, Enum):
    NOT = "not"
    AND = "and"
    OR = "or"
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    LENGTH = "length"
    AT = "at"
    SINGLETON = "singleton"
    CONCAT = "concat"


@dataclass(frozen=True, slots=True)
class Operation:
    operator: Operator
    operands: tuple[Expr, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.operator, Operator):
            raise TypeError("Operator must belong to the supported language")
        operands = tuple(self.operands)
        arity = 1 if self.operator in (Operator.NOT, Operator.LENGTH, Operator.SINGLETON) else 2
        if len(operands) != arity:
            raise ValueError(f"{self.operator.value} requires {arity} operands")
        for expr in operands:
            require_expr(expr)
        object.__setattr__(self, "operands", operands)


class QuantifierKind(str, Enum):
    ALL = "all"
    ANY = "any"
    COUNT = "count"


@dataclass(frozen=True, slots=True)
class Quantifier:
    kind: QuantifierKind
    variable: str
    source: Expr
    predicate: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.kind, QuantifierKind):
            raise TypeError("Unknown quantifier")
        if type(self.variable) is not str or not self.variable:
            raise ValueError("Quantifier variable must be a nonempty string")
        require_expr(self.source)
        require_expr(self.predicate)


type Expr = Literal | Variable | Field | Record | Operation | Quantifier


def require_expr(expr: object) -> None:
    if not isinstance(expr, (Literal, Variable, Field, Record, Operation, Quantifier)):
        raise TypeError(f"Unsupported expression: {type(expr).__name__}")


def literal(value: object, typ: Type | None = None) -> Literal:
    """Convenience constructor; collections require an explicit structural type."""
    if typ is None:
        typ = {
            bool: Primitive.BOOL,
            int: Primitive.INT,
            str: Primitive.STRING,
            type(None): Primitive.UNIT,
        }.get(type(value))
        if typ is None:
            raise TypeError("A collection literal requires an explicit type")
    return Literal(freeze(value), typ)


def infer_type(expr: Expr, schema: Mapping[str, Type]) -> Type:
    require_expr(expr)
    if isinstance(expr, Literal):
        return expr.type
    if isinstance(expr, Variable):
        if expr.name not in schema:
            raise TypeError(f"Undeclared variable: {expr.name}")
        require_type(schema[expr.name])
        return schema[expr.name]
    if isinstance(expr, Field):
        record_type = infer_type(expr.record, schema)
        if not isinstance(record_type, RecordType) or expr.name not in dict(record_type.fields):
            raise TypeError(f"Unknown record field: {expr.name}")
        return dict(record_type.fields)[expr.name]
    if isinstance(expr, Record):
        return RecordType(tuple((name, infer_type(value, schema)) for name, value in expr.fields))
    if isinstance(expr, Quantifier):
        if expr.variable in schema:
            raise TypeError(f"Quantifier variable shadows a declaration: {expr.variable}")
        source = infer_type(expr.source, schema)
        if not isinstance(source, SequenceType):
            raise TypeError("Quantifier source must be a finite sequence")
        if infer_type(expr.predicate, {**schema, expr.variable: source.element}) != Primitive.BOOL:
            raise TypeError("Quantifier predicate must be boolean")
        return Primitive.INT if expr.kind == QuantifierKind.COUNT else Primitive.BOOL

    types = tuple(infer_type(operand, schema) for operand in expr.operands)
    op = expr.operator
    if op == Operator.SINGLETON:
        return SequenceType(types[0])
    if op == Operator.CONCAT and isinstance(types[0], SequenceType) and types[0] == types[1]:
        return types[0]
    if op in (Operator.EQ, Operator.NE) and types[0] == types[1]:
        return Primitive.BOOL
    if op in (Operator.NOT, Operator.AND, Operator.OR) and all(t == Primitive.BOOL for t in types):
        return Primitive.BOOL
    if op in (Operator.LT, Operator.LE, Operator.GT, Operator.GE) and types == (Primitive.INT,) * 2:
        return Primitive.BOOL
    if op in (Operator.ADD, Operator.SUB, Operator.MUL) and types == (Primitive.INT,) * 2:
        return Primitive.INT
    if op == Operator.LENGTH and isinstance(types[0], SequenceType):
        return Primitive.INT
    if op == Operator.AT and isinstance(types[0], SequenceType) and types[1] == Primitive.INT:
        return types[0].element
    raise TypeError(f"Invalid operand types for {op.value}: {types!r}")


def dependencies(expr: Expr) -> frozenset[str]:
    require_expr(expr)
    if isinstance(expr, Literal):
        return frozenset()
    if isinstance(expr, Variable):
        return frozenset((expr.name,))
    if isinstance(expr, Field):
        return dependencies(expr.record)
    if isinstance(expr, Record):
        return frozenset().union(*(dependencies(value) for _, value in expr.fields))
    if isinstance(expr, Quantifier):
        return dependencies(expr.source) | (dependencies(expr.predicate) - {expr.variable})
    return frozenset().union(*(dependencies(operand) for operand in expr.operands))


@dataclass(frozen=True, slots=True)
class Evaluation:
    value: Value = None
    missing: frozenset[str] = frozenset()
    error: str | None = None

    @property
    def known(self) -> bool:
        return not self.missing and self.error is None

    @property
    def is_true(self) -> bool:
        return self.known and self.value is True

    def __bool__(self) -> bool:
        raise TypeError("Inspect Evaluation.known, .is_true, .missing, or .error explicitly")


def _canonical_value(value: Value) -> bool:
    """Exclude subclasses with mutable or overridden access from identity reuse."""
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is tuple:
        return all(_canonical_value(item) for item in value)
    if type(value) is FrozenMap:
        return all(_canonical_value(item) for _, item in value.entries)
    return False


def _canonical_type(typ: Type) -> bool:
    if type(typ) is Primitive:
        return True
    if type(typ) is SequenceType:
        return _canonical_type(typ.element)
    if type(typ) is RecordType:
        return all(_canonical_type(field) for _, field in typ.fields)
    return False


class _ConformanceMemo:
    """Bound successful immutable-record checks to one expression evaluation.

    Strong references prevent identity reuse. At capacity, uncached checks keep
    their ordinary semantics; no predicate evaluation or input freezing is skipped.
    """

    __slots__ = ("_validated", "limit")

    def __init__(self, limit: int = 4096):
        self.limit = limit
        self._validated: dict[tuple[int, int], tuple[Value, Type]] = {}

    def conforms(self, value: Value, typ: Type) -> bool:
        key = (id(value), id(typ))
        if type(value) is FrozenMap and key in self._validated:
            return True
        valid = conforms(value, typ)
        if (
            valid
            and type(value) is FrozenMap
            and len(self._validated) < self.limit
            and _canonical_type(typ)
            and _canonical_value(value)
        ):
            self._validated[key] = (value, typ)
        return valid


def evaluate(expr: Expr, bindings: Mapping[str, Value], schema: Mapping[str, Type]) -> Evaluation:
    """Evaluate a typed expression; missing values and errors never become approval.

    Operators evaluate all operands. Errors remain errors even in ``false AND e``.
    Missing evidence uses three-valued boolean logic: ``false AND unknown`` is
    false and ``true OR unknown`` is true. Missing is distinct from a unit value.
    """
    try:
        infer_type(expr, schema)
        return _evaluate(expr, bindings, schema, _ConformanceMemo())
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        return Evaluation(error=str(exc))


def evaluate_rows(
    quantifier: Quantifier,
    items: tuple[Value, ...],
    bindings: Mapping[str, Value],
    schema: Mapping[str, Type],
) -> tuple[Evaluation, ...]:
    """``quantifier``'s predicate for each item, as ``evaluate`` computes it inside.

    Items are evaluated in order. An error is returned in place of the item that
    raised it and ends the tuple, as it would end the enclosing evaluation.
    """
    results = []
    try:
        element = infer_type(quantifier.source, schema).element
        predicate_schema = {**schema, quantifier.variable: element}
        memo = _ConformanceMemo()
        for item in items:
            results.append(
                _evaluate(
                    quantifier.predicate,
                    {**bindings, quantifier.variable: item},
                    predicate_schema,
                    memo,
                )
            )
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        results.append(Evaluation(error=str(exc)))
    return tuple(results)


def _evaluate(
    expr: Expr,
    bindings: Mapping[str, Value],
    schema: Mapping[str, Type],
    memo: _ConformanceMemo | None = None,
) -> Evaluation:
    """Evaluate recursively; omitting the memo retains the uncached reference path."""
    if isinstance(expr, Literal):
        return Evaluation(value=expr.value)
    if isinstance(expr, Variable):
        if expr.name not in bindings:
            return Evaluation(missing=frozenset((expr.name,)))
        supplied = bindings[expr.name]
        value = freeze(supplied)
        typ = schema[expr.name]
        valid = (
            memo.conforms(value, typ)
            if memo is not None and type(supplied) is FrozenMap
            else conforms(value, typ)
        )
        if not valid:
            raise TypeError(f"Binding does not conform to declared type: {expr.name}")
        return Evaluation(value=value)
    if isinstance(expr, Field):
        record = _evaluate(expr.record, bindings, schema, memo)
        return Evaluation(value=record.value[expr.name]) if record.known else record
    if isinstance(expr, Record):
        fields = tuple(
            (name, _evaluate(value, bindings, schema, memo)) for name, value in expr.fields
        )
        missing = frozenset().union(*(result.missing for _, result in fields))
        return (
            Evaluation(missing=missing)
            if missing
            else Evaluation(value=freeze({name: result.value for name, result in fields}))
        )
    if isinstance(expr, Quantifier):
        source = _evaluate(expr.source, bindings, schema, memo)
        if not source.known:
            return source
        source_type = infer_type(expr.source, schema)
        predicate_schema = {**schema, expr.variable: source_type.element}
        results = tuple(
            _evaluate(expr.predicate, {**bindings, expr.variable: item}, predicate_schema, memo)
            for item in source.value
        )
        if expr.kind == QuantifierKind.COUNT:
            missing = frozenset().union(*(result.missing for result in results))
            return (
                Evaluation(missing=missing)
                if missing
                else Evaluation(value=sum(result.value is True for result in results))
            )
        decisive = expr.kind == QuantifierKind.ANY
        if any(result.known and result.value is decisive for result in results):
            return Evaluation(value=decisive)
        missing = frozenset().union(*(result.missing for result in results))
        return Evaluation(missing=missing) if missing else Evaluation(value=not decisive)

    results = tuple(_evaluate(operand, bindings, schema, memo) for operand in expr.operands)
    missing = frozenset().union(*(result.missing for result in results))
    op = expr.operator
    if op == Operator.AND and any(result.known and result.value is False for result in results):
        return Evaluation(value=False)
    if op == Operator.OR and any(result.is_true for result in results):
        return Evaluation(value=True)
    if missing:
        return Evaluation(missing=missing)
    values = tuple(result.value for result in results)
    a = values[0]
    if op == Operator.NOT:
        return Evaluation(value=not a)
    if op == Operator.LENGTH:
        return Evaluation(value=len(a))
    if op == Operator.SINGLETON:
        return Evaluation(value=(a,))
    b = values[1]
    if op == Operator.AT:
        if b < 0 or b >= len(a):
            raise IndexError("Sequence index out of bounds")
        return Evaluation(value=a[b])
    operations = {
        Operator.AND: lambda: a and b,
        Operator.OR: lambda: a or b,
        Operator.EQ: lambda: value_equal(a, b),
        Operator.NE: lambda: not value_equal(a, b),
        Operator.LT: lambda: a < b,
        Operator.LE: lambda: a <= b,
        Operator.GT: lambda: a > b,
        Operator.GE: lambda: a >= b,
        Operator.ADD: lambda: a + b,
        Operator.SUB: lambda: a - b,
        Operator.MUL: lambda: a * b,
        Operator.CONCAT: lambda: a + b,
    }
    return Evaluation(value=operations[op]())
