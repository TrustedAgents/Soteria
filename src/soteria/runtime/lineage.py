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
    sources, computations = dict(recipe.sources), dict(recipe.computations)
    root = recipe.expression, tuple(path)
    memo, expanded = {}, {}
    pending = [(root, False)]
    while pending:
        key, ready = pending.pop()
        if key in memo:
            continue
        expr, projection = key
        if ready:
            children, transformation = expanded.pop(key)
            origins = tuple(
                dict.fromkeys(
                    Origin(origin.source, (transformation,) + origin.transformations)
                    if transformation is not None
                    else origin
                    for child in children
                    for origin in memo[child]
                )
            )
            memo[key] = origins
            continue
        if isinstance(expr, Literal):
            memo[key] = ()
            continue
        if isinstance(expr, Variable):
            if expr.name in sources:
                source = sources[expr.name]
                memo[key] = (Origin(ResultReference(source.call_id, source.path + projection)),)
                continue
            children = ((computations[expr.name], projection),)
            transformation = None
        elif isinstance(expr, Field):
            children = ((expr.record, (expr.name,) + projection),)
            transformation = None
        elif isinstance(expr, Record):
            if projection:
                field, *rest = projection
                if field not in dict(expr.fields):
                    raise UnsupportedLineage("Argument projection is not a declared record field")
                children = ((dict(expr.fields)[field], tuple(rest)),)
            else:
                children = tuple((value, ()) for _, value in expr.fields)
            transformation = None
        elif isinstance(expr, Operation):
            op = expr.operator
            if op == Operator.AT:
                index = expr.operands[1]
                if (
                    not isinstance(index, Literal)
                    or type(index.value) is not int
                    or index.value < 0
                ):
                    raise UnsupportedLineage("Dynamic index lineage is not supported")
                children = ((expr.operands[0], (index.value,) + projection),)
                transformation = None
            elif op in (Operator.SINGLETON, Operator.CONCAT) or projection:
                raise UnsupportedLineage("Constructed sequence lineage is not supported")
            else:
                children = tuple((value, ()) for value in expr.operands)
                transformation = op
        else:
            raise UnsupportedLineage("Quantified lineage is not supported")
        expanded[key] = children, transformation
        pending.append((key, True))
        pending.extend((child, False) for child in children if child not in memo)
    return memo[root]
