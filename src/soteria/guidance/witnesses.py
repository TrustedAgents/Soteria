"""Reduce unnecessary dependencies after checking strict expression semantics."""

from soteria.language.expressions import (
    Field,
    Literal,
    Operation,
    Operator,
    Quantifier,
    Record,
    evaluate,
    literal,
)


def available_expression(expression, bindings, schema):
    """Keep value-flow evidence while eliminating irrelevant unknown operands.

    The original evaluator always runs first, so errors hidden by a Boolean
    identity remain errors. A selected operand retains the original Boolean
    transformation; a decisive literal has no source origin. Quantifier bodies
    may be replaced only when their checked source is empty.
    """
    checked = evaluate(expression, bindings, schema)
    if checked.error:
        return expression

    def visit(expr):
        if isinstance(expr, Field):
            return Field(visit(expr.record), expr.name)
        if isinstance(expr, Record):
            return Record(tuple((name, visit(value)) for name, value in expr.fields))
        if isinstance(expr, Operation):
            operands = tuple(visit(value) for value in expr.operands)
            if expr.operator in (Operator.AND, Operator.OR):
                decisive = expr.operator == Operator.OR
                if any(
                    isinstance(value, Literal) and value.value is decisive for value in operands
                ):
                    return literal(decisive)
                # Retain the transformation on a checked decisive sourced value.
                for index, operand in enumerate(operands):
                    result = evaluate(operand, bindings, schema)
                    other = evaluate(operands[1 - index], bindings, schema)
                    if result.known and result.value is decisive and not other.known:
                        return Operation(expr.operator, (operand, literal(not decisive)))
            return Operation(expr.operator, operands)
        if isinstance(expr, Quantifier):
            source = visit(expr.source)
            result = evaluate(source, bindings, schema)
            if result.known and not result.value:
                return Quantifier(expr.kind, expr.variable, source, literal(False))
            # A quantified binder is not a missing plan variable. Leave the
            # predicate intact unless the sequence proves it is never evaluated.
            return Quantifier(expr.kind, expr.variable, source, expr.predicate)
        return expr

    return visit(expression)
