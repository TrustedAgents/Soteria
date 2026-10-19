"""Capture-avoiding expression substitution for scoped plan composition."""

from collections.abc import Mapping

from soteria.language.expressions import (
    Expr,
    Field,
    Literal,
    Operation,
    Quantifier,
    Record,
    Variable,
    dependencies,
    require_expr,
)


def names(expr: Expr) -> frozenset[str]:
    """All variable names, including quantified binders."""
    require_expr(expr)
    if isinstance(expr, Literal):
        return frozenset()
    if isinstance(expr, Variable):
        return frozenset((expr.name,))
    if isinstance(expr, Field):
        return names(expr.record)
    if isinstance(expr, Record):
        return frozenset().union(*(names(value) for _, value in expr.fields))
    if isinstance(expr, Quantifier):
        return names(expr.source) | names(expr.predicate) | {expr.variable}
    return frozenset().union(*(names(value) for value in expr.operands))


def substitute(
    expr: Expr,
    replacements: Mapping[str, Expr],
    *,
    avoid: frozenset[str] = frozenset(),
) -> Expr:
    """Simultaneously replace free variables and rename binders when necessary.

    ``avoid`` contains names from a surrounding schema that new quantified
    variables may not shadow. Source expressions are immutable and never changed.
    """
    replacements, avoid = dict(replacements), frozenset(avoid)
    for key, value in replacements.items():
        Variable(key)  # Validate the declaration name.
        require_expr(value)
    used = set(names(expr)) | set(replacements) | set(avoid)
    for value in replacements.values():
        used.update(names(value))
    counter = 0

    def fresh():
        nonlocal counter
        while True:
            value = f"_soteria_q_{counter}"
            counter += 1
            if value not in used:
                used.add(value)
                return value

    def visit(value, mapping):
        if isinstance(value, Literal):
            return value
        if isinstance(value, Variable):
            return mapping.get(value.name, value)
        if isinstance(value, Field):
            return Field(visit(value.record, mapping), value.name)
        if isinstance(value, Record):
            return Record(tuple((name, visit(child, mapping)) for name, child in value.fields))
        if isinstance(value, Operation):
            return Operation(
                value.operator, tuple(visit(child, mapping) for child in value.operands)
            )
        if isinstance(value, Quantifier):
            source = visit(value.source, mapping)
            local = {
                name: replacement for name, replacement in mapping.items() if name != value.variable
            }
            inserted = frozenset().union(
                *(
                    dependencies(local[name])
                    for name in dependencies(value.predicate) & local.keys()
                )
            )
            binder, predicate = value.variable, value.predicate
            if binder in inserted or binder in avoid:
                binder = fresh()
                predicate = visit(predicate, {value.variable: Variable(binder)})
            return Quantifier(value.kind, binder, source, visit(predicate, local))
        raise TypeError(f"Unsupported expression: {type(value).__name__}")

    return visit(expr, replacements)
