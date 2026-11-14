"""Resolve derivations against checked, immutable tool evidence."""

from dataclasses import dataclass

from soteria.language.expressions import evaluate, infer_type
from soteria.language.types import Primitive, RecordType, SequenceType, Type
from soteria.language.values import Value
from soteria.runtime.events import OutcomeStatus
from soteria.runtime.provenance import EvidenceExpression, ResultReference


class EvidenceError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ResolvedEvidence:
    value: Value
    type: Type
    sources: tuple[ResultReference, ...]


def intersects(writes, reads):
    return bool(writes and reads and ("*" in writes or "*" in reads or set(writes) & set(reads)))


def project(value, typ, path):
    """Project a checked field/index without Python coercion or negative indexing."""
    for part in path:
        if type(part) is str and isinstance(typ, RecordType) and part in dict(typ.fields):
            value, typ = value[part], dict(typ.fields)[part]
        elif type(part) is int and isinstance(typ, SequenceType) and 0 <= part < len(value):
            value, typ = value[part], typ.element
        elif type(part) is int and typ == Primitive.STRING and 0 <= part < len(value):
            value = value[part]
        else:
            raise EvidenceError("Result path is absent or incompatible with its schema")
    return value, typ


def resolve_evidence(
    recipe: EvidenceExpression, tools, events, *, as_of: int | None = None, fresh: bool = True
) -> ResolvedEvidence:
    # Local import keeps data-only event/recipe serialization independent of checking.
    from soteria.runtime.checks import check_outcome, check_precondition

    if not isinstance(recipe, EvidenceExpression):
        raise TypeError("Expected an EvidenceExpression")
    events = tuple(events)
    as_of = len(events) if as_of is None else as_of
    if type(as_of) is not int or not 0 <= as_of <= len(events):
        raise EvidenceError("Evidence cutoff must name an actual history prefix")
    by_id = {}
    for index, event in enumerate(events, 1):
        if event.index != index or event.request.id in by_id or event.request.tool not in tools:
            raise EvidenceError("Evidence history must be contiguous with unique registered calls")
        by_id[event.request.id] = event
    values, schema = {}, {}
    for name, reference in recipe.sources:
        event = by_id.get(reference.call_id)
        if event is None or event.index > as_of:
            raise EvidenceError("Source result was not available at the required history prefix")
        tool = tools[event.request.tool]
        if event.outcome.status != OutcomeStatus.SUCCESS or any(
            check.blocks
            for check in (
                check_precondition(tool, event.request.arguments),
                *check_outcome(tool, event.request.arguments, event.outcome),
            )
        ):
            raise EvidenceError("Source is not a successful result satisfying its tool contract")
        if fresh and any(
            intersects(tools[later.request.tool].effects.writes, tool.effects.reads)
            for later in events[event.index : as_of]
        ):
            raise EvidenceError("Source observation was invalidated by a later attempted write")
        values[name], schema[name] = project(event.outcome.result, tool.result, reference.path)
    try:
        for name, expression in recipe.computations:
            typ = infer_type(expression, schema)
            result = evaluate(expression, values, schema)
            if not result.known or result.error:
                raise EvidenceError(result.error or "Derivation node could not be evaluated")
            schema[name], values[name] = typ, result.value
        typ = infer_type(recipe.expression, schema)
        result = evaluate(recipe.expression, values, schema)
    except (ValueError, TypeError) as exc:
        raise EvidenceError(str(exc)) from exc
    if not result.known or result.error:
        raise EvidenceError(result.error or "Derivation could not be evaluated")
    return ResolvedEvidence(result.value, typ, tuple(ref for _, ref in recipe.sources))
