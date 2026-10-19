"""Data-only derivation recipes; references alone grant no execution authority."""

from dataclasses import dataclass

from soteria.language.decoding import record, sequence
from soteria.language.encoding import expression_data, expression_from_data
from soteria.language.expressions import Expr, Variable, dependencies, literal, require_expr
from soteria.language.names import require_name
from soteria.language.substitution import substitute
from soteria.language.types import Type
from soteria.language.values import freeze, value_key


@dataclass(frozen=True, slots=True)
class ResultReference:
    call_id: str
    path: tuple[str | int, ...] = ()

    def __post_init__(self):
        require_name(self.call_id)
        path = tuple(self.path)
        if any(type(part) not in (str, int) or type(part) is int and part < 0 for part in path):
            raise ValueError("Result paths use field names and nonnegative integer indices")
        object.__setattr__(self, "path", path)


@dataclass(frozen=True, slots=True)
class EvidenceExpression:
    expression: Expr
    sources: tuple[tuple[str, ResultReference], ...] = ()

    def __post_init__(self):
        require_expr(self.expression)
        sources = tuple((name, reference) for name, reference in self.sources)
        for name, reference in sources:
            require_name(name)
            if not isinstance(reference, ResultReference):
                raise TypeError("Evidence sources must refer to actual result fields")
        names = {name for name, _ in sources}
        if len(names) != len(sources):
            raise ValueError("Duplicate evidence source binding")
        if dependencies(self.expression) != names:
            raise ValueError(
                "Every free variable needs a source; unused source claims are rejected"
            )
        object.__setattr__(self, "sources", tuple(sorted(sources)))

    @classmethod
    def from_result(cls, call_id, path=()):
        return cls(Variable("_evidence0"), (("_evidence0", ResultReference(call_id, path)),))

    @classmethod
    def from_value(cls, value, typ: Type):
        return cls(literal(value, typ))


def compose_evidence(
    expression: Expr, bindings: dict[str, EvidenceExpression]
) -> EvidenceExpression:
    """Substitute derivations simultaneously, retaining sources and lexical scope."""
    required = dependencies(expression)
    if not required <= bindings.keys():
        raise ValueError(f"Missing derivations: {sorted(required - bindings.keys())}")
    recipes = {name: bindings[name] for name in required}
    if any(not isinstance(recipe, EvidenceExpression) for recipe in recipes.values()):
        raise TypeError("Derivation bindings must be EvidenceExpressions")
    sources = sorted(
        {reference for recipe in recipes.values() for _, reference in recipe.sources},
        key=lambda ref: (ref.call_id, value_key(ref.path)),
    )
    names = {reference: f"_evidence{index}" for index, reference in enumerate(sources)}
    reserved = frozenset(names.values())
    replacements = {
        name: substitute(
            recipe.expression,
            {variable: Variable(names[reference]) for variable, reference in recipe.sources},
            avoid=reserved,
        )
        for name, recipe in recipes.items()
    }
    combined = substitute(expression, replacements, avoid=reserved)
    used = dependencies(combined)
    return EvidenceExpression(
        combined, tuple((name, reference) for reference, name in names.items() if name in used)
    )


def evidence_data(recipe: EvidenceExpression):
    return freeze(
        {
            "expression": expression_data(recipe.expression),
            "sources": tuple(
                {"name": name, "call": source.call_id, "path": source.path}
                for name, source in recipe.sources
            ),
        }
    )


def evidence_from_data(value):
    record(value, "expression sources", "evidence expression")
    sources = []
    for source in sequence(value["sources"], "Evidence sources"):
        record(source, "name call path", "result reference")
        sources.append(
            (
                source["name"],
                ResultReference(source["call"], sequence(source["path"], "Result path")),
            )
        )
    return EvidenceExpression(expression_from_data(value["expression"]), tuple(sources))
