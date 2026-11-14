"""Data-only derivation graphs; references alone grant no execution authority."""

from dataclasses import dataclass

from soteria.language.decoding import record, sequence
from soteria.language.encoding import expression_data, expression_from_data
from soteria.language.expressions import (
    Expr,
    Literal,
    Variable,
    dependencies,
    literal,
    require_expr,
)
from soteria.language.names import require_name
from soteria.language.substitution import substitute
from soteria.language.types import Type
from soteria.language.values import freeze, value_key

EVIDENCE_GRAPH_FORMAT = "soteria.evidence.v2"
MAX_COMPUTATIONS = 4096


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
    # Each immutable node may reference only source leaves and earlier nodes.
    # Sharing survives serialization, evaluation, and lineage analysis.
    computations: tuple[tuple[str, Expr], ...] = ()

    def __post_init__(self):
        require_expr(self.expression)
        sources = tuple((name, reference) for name, reference in self.sources)
        computations = tuple((name, expr) for name, expr in self.computations)
        if len(computations) > MAX_COMPUTATIONS:
            raise ValueError("Evidence graph exceeds its distinct-computation limit")
        for name, reference in sources:
            require_name(name)
            if not isinstance(reference, ResultReference):
                raise TypeError("Evidence sources must refer to actual result fields")
        names = {name for name, _ in sources}
        if len(names) != len(sources):
            raise ValueError("Duplicate evidence source binding")
        for name, expr in computations:
            require_name(name)
            require_expr(expr)
            if name in names:
                raise ValueError("Duplicate evidence computation/source binding")
            if not dependencies(expr) <= names:
                raise ValueError("Evidence graph has a cyclic, forward, or dangling reference")
            names.add(name)
        used = set(dependencies(self.expression))
        if not used <= names:
            raise ValueError("Every free variable needs a source or earlier computation")
        for name, expr in reversed(computations):
            if name not in used:
                raise ValueError("Unused evidence computation claims are rejected")
            used.remove(name)
            used.update(dependencies(expr))
        if used != {name for name, _ in sources}:
            raise ValueError(
                "Every free variable needs a source; unused source claims are rejected"
            )
        object.__setattr__(self, "sources", tuple(sorted(sources)))
        object.__setattr__(self, "computations", computations)

    @classmethod
    def from_result(cls, call_id, path=()):
        return cls(Variable("_evidence0"), (("_evidence0", ResultReference(call_id, path)),))

    @classmethod
    def from_value(cls, value, typ: Type):
        return cls(literal(value, typ))


def compose_evidence(
    expression: Expr, bindings: dict[str, EvidenceExpression]
) -> EvidenceExpression:
    """Compose a topological graph without expanding earlier computations.

    Node names are local and canonical, not external capabilities. Equal nodes
    share only when both their operation and exact source dependencies agree.
    Capture-avoiding substitution preserves quantified expression scope.
    """
    required = dependencies(expression)
    if not required <= bindings.keys():
        raise ValueError(f"Missing derivations: {sorted(required - bindings.keys())}")
    recipes = {name: bindings[name] for name in sorted(required)}
    if any(not isinstance(recipe, EvidenceExpression) for recipe in recipes.values()):
        raise TypeError("Derivation bindings must be EvidenceExpressions")
    sources = sorted(
        {reference for recipe in recipes.values() for _, reference in recipe.sources},
        key=lambda ref: (ref.call_id, value_key(ref.path)),
    )
    names = {reference: f"_evidence{index}" for index, reference in enumerate(sources)}
    nodes = []
    interned = {}

    def intern(expr):
        if isinstance(expr, (Literal, Variable)):
            return expr
        if expr not in interned:
            if len(nodes) >= MAX_COMPUTATIONS:
                raise ValueError("Evidence graph exceeds its distinct-computation limit")
            name = f"_computation{len(nodes)}"
            nodes.append((name, expr))
            interned[expr] = Variable(name)
        return interned[expr]

    replacements = {}
    for name, recipe in recipes.items():
        mapping = {variable: Variable(names[reference]) for variable, reference in recipe.sources}
        for node, expr in recipe.computations:
            mapped = substitute(
                expr,
                mapping,
                avoid=frozenset(names.values()) | set(mapping) | {name for name, _ in nodes},
            )
            mapping[node] = intern(mapped)
        mapped = substitute(
            recipe.expression,
            mapping,
            avoid=frozenset(names.values()) | set(mapping) | {name for name, _ in nodes},
        )
        replacements[name] = intern(mapped)
    reserved = frozenset(names.values()) | {name for name, _ in nodes}
    combined = substitute(expression, replacements, avoid=reserved)
    # Direct aliases can make a promoted node unnecessary. Retain exactly the
    # transitive graph reachable from the expression, rejecting unused claims.
    used = set(dependencies(combined))
    kept = []
    for name, expr in reversed(nodes):
        if name in used:
            kept.append((name, expr))
            used.remove(name)
            used.update(dependencies(expr))
    return EvidenceExpression(
        combined,
        tuple((name, reference) for reference, name in names.items() if name in used),
        tuple(reversed(kept)),
    )


def evidence_data(recipe: EvidenceExpression):
    data = {
        "expression": expression_data(recipe.expression),
        "sources": tuple(
            {"name": name, "call": source.call_id, "path": source.path}
            for name, source in recipe.sources
        ),
    }
    if recipe.computations:
        data.update(
            format=EVIDENCE_GRAPH_FORMAT,
            computations=tuple(
                {"name": name, "expression": expression_data(expr)}
                for name, expr in recipe.computations
            ),
        )
    return freeze(data)


def evidence_from_data(value):
    # Legacy tree recipes remain valid input and retain their canonical encoding.
    graph = "format" in value
    record(
        value,
        "format expression sources computations" if graph else "expression sources",
        "evidence expression",
    )
    if graph and value["format"] != EVIDENCE_GRAPH_FORMAT:
        raise ValueError("Incompatible evidence graph format")
    sources = []
    for source in sequence(value["sources"], "Evidence sources"):
        record(source, "name call path", "result reference")
        sources.append(
            (
                source["name"],
                ResultReference(source["call"], sequence(source["path"], "Result path")),
            )
        )
    nodes = []
    for node in sequence(value["computations"], "Evidence computations") if graph else ():
        record(node, "name expression", "evidence computation")
        nodes.append((node["name"], expression_from_data(node["expression"])))
    return EvidenceExpression(
        expression_from_data(value["expression"]), tuple(sources), tuple(nodes)
    )
