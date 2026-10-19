"""Exact field lineage for the supported structural/scalar recipe fragment."""

from dataclasses import dataclass

from soteria.language.expressions import Field, Literal, Operation, Operator, Record, Variable
from soteria.runtime.provenance import ResultReference


class UnsupportedLineage(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Origin:
    source: ResultReference
    transformations: tuple[Operator, ...] = ()


def argument_origins(recipe, path):
    sources = dict(recipe.sources)

    def visit(expr, projection=(), transforms=()):
        if isinstance(expr, Literal):
            return ()
        if isinstance(expr, Variable):
            source = sources[expr.name]
            return (Origin(ResultReference(source.call_id, source.path + projection), transforms),)
        if isinstance(expr, Field):
            return visit(expr.record, (expr.name,) + projection, transforms)
        if isinstance(expr, Record):
            if projection:
                field, *rest = projection
                if field not in dict(expr.fields):
                    raise UnsupportedLineage("Argument projection is not a declared record field")
                return visit(dict(expr.fields)[field], tuple(rest), transforms)
            return tuple(
                origin for _, value in expr.fields for origin in visit(value, (), transforms)
            )
        if isinstance(expr, Operation):
            op = expr.operator
            if op == Operator.AT:
                index = expr.operands[1]
                if (
                    not isinstance(index, Literal)
                    or type(index.value) is not int
                    or index.value < 0
                ):
                    raise UnsupportedLineage("Dynamic index lineage is not supported")
                return visit(expr.operands[0], (index.value,) + projection, transforms)
            if op in (Operator.SINGLETON, Operator.CONCAT) or projection:
                raise UnsupportedLineage("Constructed sequence lineage is not supported")
            return tuple(
                origin
                for operand in expr.operands
                for origin in visit(operand, (), transforms + (op,))
            )
        raise UnsupportedLineage("Quantified lineage is not supported")

    return visit(recipe.expression, tuple(path))
