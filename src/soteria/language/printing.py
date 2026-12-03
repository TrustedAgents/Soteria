"""Expressions as the text an author would write, for messages to a planner.

``expression_text`` is the inverse of the Python expression parser for every form
that parser accepts: parsing the text gives the expression back. ``atoms`` lists
the comparisons and facts a Boolean combination is made of, so a message can say
which of them held.
"""

import json
from collections.abc import Mapping

from soteria.language.expressions import (
    Expr,
    Field,
    Literal,
    Operation,
    Operator,
    Quantifier,
    Record,
    Variable,
    dependencies,
)
from soteria.language.values import thaw

_INFIX = {
    Operator.OR: ("or", 1),
    Operator.AND: ("and", 2),
    Operator.EQ: ("==", 4),
    Operator.NE: ("!=", 4),
    Operator.LT: ("<", 4),
    Operator.LE: ("<=", 4),
    Operator.GT: (">", 4),
    Operator.GE: (">=", 4),
    Operator.ADD: ("+", 5),
    Operator.SUB: ("-", 5),
    Operator.MUL: ("*", 6),
}
_NOT, _ATOM = 3, 7
# The parser gives bound variables generated names; a reader gets short ones.
_GENERATED = "_soteria_q_"
_SHORT = "xyzwuvpqrst"


def _literal(value):
    value = thaw(value)
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_literal(item) for item in value) + "]"
    if isinstance(value, Mapping):
        return "{" + ", ".join(f"{json.dumps(k)}: {_literal(v)}" for k, v in value.items()) + "}"
    return repr(value)


def _text(expr: Expr, names: Mapping[str, str]) -> tuple[str, int]:
    """The text of ``expr`` and how tightly its outermost operator binds."""

    def inside(part, level):
        text, own = _text(part, names)
        return f"({text})" if own < level else text

    if isinstance(expr, Literal):
        return _literal(expr.value), _ATOM
    if isinstance(expr, Variable):
        return names.get(expr.name, expr.name), _ATOM
    if isinstance(expr, Field):
        return f"{inside(expr.record, _ATOM)}.{expr.name}", _ATOM
    if isinstance(expr, Record):
        fields = ", ".join(f"{json.dumps(name)}: {inside(value, 0)}" for name, value in expr.fields)
        return "{" + fields + "}", _ATOM
    if isinstance(expr, Quantifier):
        variable = expr.variable
        if variable.startswith(_GENERATED):
            # The first short name that no visible variable already has.
            taken = set(names.values()) | (dependencies(expr) - set(names))
            variable = next(
                name
                for name in (*_SHORT, *(f"x{number}" for number in range(len(taken) + 1)))
                if name not in taken
            )
        bound = {name: text for name, text in names.items() if name != expr.variable}
        bound[expr.variable] = variable
        predicate, _ = _text(expr.predicate, bound)
        source, _ = _text(expr.source, names)
        return f"{expr.kind.value}({predicate} for {variable} in {source})", _ATOM
    if not isinstance(expr, Operation):
        raise TypeError(f"Unsupported expression: {type(expr).__name__}")
    operator, operands = expr.operator, expr.operands
    if operator == Operator.NOT:
        return f"not {inside(operands[0], _NOT)}", _NOT
    if operator == Operator.LENGTH:
        return f"len({inside(operands[0], 0)})", _ATOM
    if operator == Operator.SINGLETON:
        return f"singleton({inside(operands[0], 0)})", _ATOM
    if operator == Operator.CONCAT:
        return f"concat({inside(operands[0], 0)}, {inside(operands[1], 0)})", _ATOM
    if operator == Operator.AT:
        return f"{inside(operands[0], _ATOM)}[{inside(operands[1], 0)}]", _ATOM
    symbol, level = _INFIX[operator]
    # Chains of one associative operator need no parentheses on the left; a
    # comparison is not chained, so both of its sides bind tighter.
    left = level if operator in (Operator.AND, Operator.OR, Operator.ADD, Operator.MUL) else level + 1
    if operator == Operator.SUB:
        left = level
    return f"{inside(operands[0], left)} {symbol} {inside(operands[1], level + 1)}", level


def expression_text(expr: Expr, names: Mapping[str, str] | None = None) -> str:
    """``expr`` as source text. ``names`` replaces variable names, such as generated ones."""
    return _text(expr, names or {})[0]


def atoms(expr: Expr) -> tuple[Expr, ...]:
    """The parts of an ``and``/``or``/``not`` combination that are not such a combination."""
    if isinstance(expr, Operation) and expr.operator in (Operator.AND, Operator.OR, Operator.NOT):
        found = []
        for operand in expr.operands:
            found += [part for part in atoms(operand) if part not in found]
        return tuple(found)
    return (expr,)
