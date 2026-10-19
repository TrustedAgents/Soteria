"""Check argument origins at each actual call's original authorization prefix."""

from soteria.language.values import value_equal
from soteria.runtime.evidence import EvidenceError, resolve_evidence
from soteria.runtime.lineage import UnsupportedLineage, argument_origins


def check_argument_sources(spec, tools, events, pending=None):
    from soteria.runtime.checks import CheckResult, CheckStatus

    calls = [(event.request, event.index - 1) for event in events]
    if pending is not None:
        calls.append((pending, len(events)))
    by_id = {event.request.id: event for event in events}
    for requirement in spec.argument_sources:
        for request, cutoff in calls:
            if request.tool != requirement.tool:
                continue
            if request.derivation is None:
                return CheckResult(
                    spec.id,
                    CheckStatus.UNCHECKABLE,
                    f"Call {request.id} has no checked argument derivation",
                )
            try:
                resolved = resolve_evidence(
                    request.derivation, tools, events, as_of=cutoff, fresh=requirement.fresh
                )
                if not value_equal(resolved.value, request.arguments):
                    return CheckResult(
                        spec.id,
                        CheckStatus.VIOLATED,
                        "Recorded arguments differ from their derivation",
                    )
                origins = argument_origins(request.derivation, requirement.argument_path)
            except (EvidenceError, UnsupportedLineage) as exc:
                return CheckResult(spec.id, CheckStatus.UNCHECKABLE, str(exc))
            if not any(
                by_id[origin.source.call_id].request.tool == requirement.source_tool
                and origin.source.path == requirement.result_path
                and set(origin.transformations) <= set(requirement.transformations)
                for origin in origins
            ):
                return CheckResult(
                    spec.id,
                    CheckStatus.VIOLATED,
                    f"Call {request.id} argument {requirement.argument_path} lacks the required result-field origin",
                )
    return CheckResult(spec.id, CheckStatus.SATISFIED)
